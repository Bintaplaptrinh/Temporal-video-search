"""Speech transcription for the video corpus (PhoWhisper).

Why this exists: most Known-Item Search queries describe what was *said*, not
what is on screen  -  "Mẩu tin giới thiệu về đàn hổ..." is narration. A purely
visual index cannot reach that, and a frame of a tiger enclosure looks like
every other tiger enclosure. Transcribing the audio track gives retrieval a
second, independent channel in the same language the query is written in.

Segments keep their timestamps, so a transcript hit resolves to a frame index
just like a visual hit does.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
SAMPLE_RATE = 16000


@dataclass
class TranscriptSegment:
    start_sec: float
    end_sec: float
    text: str


class AudioUnavailable(RuntimeError):
    """Raised when a video carries no usable audio track."""


def has_audio(video_path: str | Path) -> bool:
    """True when the container declares at least one audio stream."""
    try:
        result = subprocess.run(
            [
                FFPROBE, "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "audio" in (result.stdout or "")


def extract_audio(video_path: str | Path, out_path: str | Path) -> Path:
    """Decode the audio track to 16 kHz mono WAV, which is what Whisper wants."""
    out = Path(out_path)
    process = subprocess.run(
        [
            FFMPEG, "-y", "-i", str(video_path),
            "-vn",                      # drop video: we only need the audio
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(out),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if process.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise AudioUnavailable(
            f"ffmpeg could not extract audio from {Path(video_path).name}: "
            f"{(process.stderr or '').strip()[-200:]}"
        )
    return out


def _pipeline():
    """PhoWhisper, sharing the Voice Assistant's pipeline when it is available.

    Reusing ``llm.audio.stt`` means one set of weights in VRAM whether the user
    is talking to Klara or transcribing a corpus; the local fallback keeps
    Vision Center working if that module ever moves.
    """
    try:
        from llm.audio.stt import load_stt_model

        return load_stt_model()
    except ImportError:
        import torch
        from transformers import pipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return pipeline(
            "automatic-speech-recognition", model="vinai/PhoWhisper-base", device=device
        )


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


#: Whisper's native receptive field. Windows are cut here rather than letting
#: the pipeline chunk internally, because PhoWhisper does not emit usable
#: timestamp tokens  -  measured on a 598 s video, it returned a single chunk
#: stamped ``(None, None)``. Slicing the waveform ourselves makes every segment
#: time exact by construction, and turned out to be ~3x faster as well.
WINDOW_S = 30.0
#: Small overlap so a word spoken across a boundary survives in one window.
HOP_S = 28.0


def transcribe_wav(wav_path: str | Path, batch_size: int = 8, language: str = "vi") -> list[TranscriptSegment]:
    """Transcribe a 16 kHz mono WAV into fixed, exactly-timed windows."""
    import soundfile as sf

    audio, sample_rate = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    total = len(audio) / float(sample_rate) if sample_rate else 0.0
    if total <= 0:
        return []

    windows: list[dict[str, Any]] = []
    starts: list[float] = []
    offset = 0.0
    while offset < total:
        chunk = audio[int(offset * sample_rate) : int((offset + WINDOW_S) * sample_rate)]
        if len(chunk) < sample_rate * 0.5:  # trailing sliver, nothing to hear
            break
        windows.append({"raw": chunk, "sampling_rate": sample_rate})
        starts.append(offset)
        offset += HOP_S

    if not windows:
        return []

    outputs = _pipeline()(
        windows,
        batch_size=batch_size,
        generate_kwargs={"task": "transcribe", "language": language},
    )

    segments: list[TranscriptSegment] = []
    for start, output in zip(starts, outputs):
        text = _clean(output.get("text", "") if isinstance(output, dict) else str(output))
        if text:
            segments.append(TranscriptSegment(start, min(start + WINDOW_S, total), text))
    return segments


def transcribe_video(
    video_path: str | Path,
    duration: float = 0.0,
    language: str = "vi",
    batch_size: int = 8,
) -> list[TranscriptSegment]:
    """Transcribe one video's speech into timestamped segments."""
    path = Path(video_path)
    if not has_audio(path):
        raise AudioUnavailable(f"{path.name} has no audio track")

    with tempfile.TemporaryDirectory(prefix="klara-vc-audio-") as workdir:
        wav = extract_audio(path, Path(workdir) / "audio.wav")
        return transcribe_wav(wav, batch_size=batch_size, language=language)


# -- query-side text handling --

#: High-frequency Vietnamese function words. They match nearly every segment,
#: so leaving them in the BM25 query buries the terms that actually discriminate.
VI_STOPWORDS = {
    "và", "của", "là", "có", "được", "cho", "với", "những", "các", "một", "này",
    "đó", "trong", "về", "khi", "đã", "sẽ", "tại", "thì", "mà", "để", "từ", "ở",
    "đến", "ra", "vào", "lên", "xuống", "rất", "cũng", "nhưng", "hoặc", "nếu",
    "vì", "do", "bị", "bởi", "như", "trên", "dưới", "sau", "trước", "còn", "đang",
    "nữa", "chỉ", "thấy", "người", "việc", "cái", "con", "chiếc", "hỏi", "gì",
    "the", "and", "for", "with", "that", "this", "have", "from", "what",
}

_WORD = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def query_terms(text: str, extra: Iterable[str] = ()) -> list[str]:
    """Content words from a query, ready to build an FTS5 MATCH expression."""
    terms: list[str] = []
    seen: set[str] = set()
    for source in (text, *extra):
        for word in _WORD.findall((source or "").lower()):
            if len(word) < 2 or word in VI_STOPWORDS or word in seen:
                continue
            seen.add(word)
            terms.append(word)
    return terms


def fts_match_expression(terms: list[str], limit: int = 40) -> str:
    """Build an OR query. Each term is quoted so punctuation can't break syntax.

    OR rather than AND: a narration segment will contain some of the query's
    words, never all of them, and BM25 already rewards the rare ones.
    """
    quoted = ['"' + term.replace('"', '""') + '"' for term in terms[:limit]]
    return " OR ".join(quoted)


#: Below this share of the query's content words, a transcript hit is
#: indistinguishable from background matching and earns no weight; at or above
#: the upper bound it is trusted fully. Measured on this corpus: queries that
#: really describe narration cover 0.78-0.91 of their terms, while queries that
#: describe only what is *visible* cover 0.18-0.37  -  BM25 still returns a top
#: hit for those, which is exactly the noise these bounds exclude.
COVERAGE_FLOOR = 0.35
COVERAGE_CEILING = 0.85
#: A one- or two-word query reaches full coverage trivially, so require real
#: overlap as well as a good ratio.
MIN_COVERED_TERMS = 2


def term_coverage(text: str, terms: list[str]) -> tuple[int, float]:
    """How many distinct query terms the segment actually contains."""
    if not terms:
        return 0, 0.0
    low = (text or "").lower()
    covered = sum(1 for term in set(terms) if term in low)
    return covered, covered / len(set(terms))


def speech_confidence(covered: int, coverage: float) -> float:
    """0.0 = looks like noise, 1.0 = clearly about the same subject."""
    if covered < MIN_COVERED_TERMS:
        return 0.0
    span = COVERAGE_CEILING - COVERAGE_FLOOR
    return max(0.0, min(1.0, (coverage - COVERAGE_FLOOR) / span))
