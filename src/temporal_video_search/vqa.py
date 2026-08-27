"""VQA  -  Visual Question Answering over a video corpus.

The question carries two things at once: a description of *which* video
("a woman teaching others to cook") and a question about a detail inside it
("what is the title of the recipe?"). So the retrieval stage runs on the whole
question  -  the descriptive half dominates the embedding  -  and the vision model
then reads the retrieved frames to answer the detail half.

The answer must be grounded in a frame the user can check, so the model is
required to name which of the frames it used, and that frame's index is what
gets reported.
"""
from __future__ import annotations

import time
from typing import Any

from temporal_video_search.config import get_config
from temporal_video_search.frames import load_frames
from temporal_video_search.llm import extract_json, fit_images, get_client
from temporal_video_search.query import expand_query
from temporal_video_search.retrieval import (
    VideoCandidate,
    context_frames,
    embed_query_steps,
    fuse_speech,
    search_speech,
    temporal_rank,
)
from temporal_video_search.store import FrameIndex

VQA_SYSTEM = (
    "You answer questions about video content by reading sampled frames. "
    "You only state what is actually visible in the frames. If the answer is "
    "not visible, you say so. You answer in the same language as the question. "
    "You reply with JSON only."
)

VQA_PROMPT = """Below are {n} frames sampled from the video file "{file_name}".
They are given in chronological order and correspond to these frame indices:

{listing}

Question (answer in the same language it is written in):
\"\"\"{question}\"\"\"

Read the frames carefully, including any text visible in them (titles, captions,
recipe cards, on-screen graphics). Then return JSON with:
- "answer": the direct answer. If the frames do not show it, use the exact string "KHÔNG TÌM THẤY".
- "frame": the frame index (from the list above) that your answer is based on.
- "confidence": 0.0 to 1.0.
- "evidence": one short sentence describing what in that frame supports the answer.

JSON only."""


def vqa_search(
    index: FrameIndex,
    question: str,
    top_k: int = 5,
    use_llm: bool = True,
    frames_per_video: int = 8,
    answer_candidates: int = 3,
    confident_enough: float = 0.7,
    use_audio: bool = True,
) -> dict[str, Any]:
    """Retrieve candidate videos, then answer the question from their frames."""
    started = time.time()
    expanded = expand_query(question, use_llm=use_llm)
    vectors, owners = embed_query_steps(expanded, index)
    candidates, retrieval_stats = temporal_rank(
        index,
        vectors,
        owners,
        max(1, len(expanded.step_texts)),
        top_k=max(top_k * 3, 20),
        frames_per_video=frames_per_video,
    )

    speech: dict[str, Any] = {}
    if use_audio and index.n_segments > 0:
        speech = search_speech(index, question, keywords=expanded.keywords_vi)
        candidates = fuse_speech(
            index, candidates, speech, vectors, top_k=top_k, frames_per_video=frames_per_video
        )
    else:
        candidates = candidates[:top_k]

    attempted = max(1, answer_candidates)
    results: list[dict[str, Any]] = []
    model_error: str | None = None
    for rank, candidate in enumerate(candidates[:attempted], start=1):
        answer = _answer_for(index, candidate, question, rank, frames_per_video)
        results.append(answer)
        # Each candidate costs a multi-image model call, so stop as soon as one
        # of them answers confidently instead of paying for the rest.
        if answer["answered"] and answer["confidence"] >= confident_enough:
            attempted = rank
            break
        # A model failure will repeat on every remaining candidate  -  report it
        # once rather than spending another timeout per candidate on it.
        if answer.get("model_failed"):
            model_error = answer.get("error")
            attempted = rank
            break

    # An answer found beats a higher retrieval score with nothing found.
    results.sort(key=lambda r: (r["answered"], r["confidence"], r["score"]), reverse=True)
    for position, result in enumerate(results, start=1):
        result["rank"] = position

    remaining = [
        {**c.to_dict(), "rank": None, "answered": False, "answer": None}
        for c in candidates[attempted:]
    ]

    return {
        "mode": "vqa",
        "query": question,
        "expanded": expanded.to_dict(),
        "results": results,
        "other_candidates": remaining,
        "error": model_error,
        "stats": {
            "frames_searched": index.n_frames,
            "videos_searched": index.n_videos,
            "ann": index.index_kind,
            **retrieval_stats,
            "segments_searched": index.n_segments,
            "videos_heard": len(speech),
            "audio_used": bool(speech),
            "elapsed_s": round(time.time() - started, 2),
        },
    }


def _answer_for(
    index: FrameIndex,
    candidate: VideoCandidate,
    question: str,
    rank: int,
    frames_per_video: int,
) -> dict[str, Any]:
    payload = candidate.to_dict()
    video = index.video(candidate.video_id) or {}
    payload.update(
        {
            "rank": rank,
            "duration": round(float(video.get("duration") or 0.0), 2),
            "answered": False,
            "answer": None,
            "confidence": 0.0,
            "evidence": "",
            "answer_frame_idx": candidate.best_frame_idx,
            "answer_timestamp": round(candidate.best_timestamp, 2),
            "error": None,
            #: True when the vision model itself failed, as opposed to reading
            #: the frames and finding no answer in them.
            "model_failed": False,
        }
    )

    wanted = context_frames(candidate, n=frames_per_video)
    decoded = load_frames(index, candidate.video_id, candidate.path, wanted)
    ordered = [(idx, decoded[idx]) for idx in wanted if idx in decoded]
    if not ordered:
        payload["error"] = "no frames could be decoded"
        return payload
    # Fit to the model's image budget *before* writing the frame listing, so
    # every index named in the prompt corresponds to an image actually sent.
    kept, _ = fit_images([image for _, image in ordered], get_config().vision_max_images)
    kept_ids = {id(image) for image in kept}
    ordered = [(idx, image) for idx, image in ordered if id(image) in kept_ids]
    payload["evidence_frames"] = [
        {"frame_idx": idx, "timestamp": round(idx / max(candidate.fps, 1e-6), 2)} for idx, _ in ordered
    ]

    listing = "\n".join(
        f"- frame {idx} (t={idx / max(candidate.fps, 1e-6):.1f}s)" for idx, _ in ordered
    )
    try:
        reply = get_client().vision(
            VQA_PROMPT.format(
                n=len(ordered), file_name=candidate.name, listing=listing, question=question
            ),
            [image for _, image in ordered],
            system=VQA_SYSTEM,
            max_tokens=600,
            temperature=0.1,
        )
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["model_failed"] = True
        return payload

    data = extract_json(reply)
    if not isinstance(data, dict):
        # Some replies are a plain sentence; keep it rather than losing the work.
        text = (reply or "").strip()
        if text:
            payload.update({"answered": True, "answer": text[:500], "confidence": 0.3})
        else:
            payload["error"] = "model returned no answer"
        return payload

    answer = str(data.get("answer") or "").strip()
    not_found = (not answer) or answer.upper().replace(" ", "") in {
        "KHÔNGTÌMTHẤY",
        "KHONGTIMTHAY",
        "NOTFOUND",
        "N/A",
    }
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    frame_idx = candidate.best_frame_idx
    try:
        claimed = int(data.get("frame", frame_idx))
        valid = {idx for idx, _ in ordered}
        if claimed in valid:
            frame_idx = claimed
        elif valid:
            # Model paraphrased the index; snap to the nearest frame it saw.
            frame_idx = min(valid, key=lambda i: abs(i - claimed))
    except (TypeError, ValueError):
        pass

    payload.update(
        {
            "answered": not not_found,
            "answer": None if not_found else answer,
            "confidence": 0.0 if not_found else confidence,
            "evidence": str(data.get("evidence", ""))[:400],
            "answer_frame_idx": frame_idx,
            "answer_timestamp": round(frame_idx / max(candidate.fps, 1e-6), 2),
            "frame_idx": frame_idx,
            "timestamp": round(frame_idx / max(candidate.fps, 1e-6), 2),
        }
    )
    return payload
