"""Cross-encoder reranking of retrieved candidates.

Embedding similarity is a bi-encoder score: the query and the frame never see
each other, so semantically adjacent scenes are indistinguishable (any tiger
enclosure scores well on a tiger-cub query). A cross-encoder reads the query
*and* the frames together and answers one question  -  does this document satisfy
this query  -  which is exactly the distinction retrieval cannot make.

Two backends:

``qwen``
    ``Qwen3-VL-Reranker-2B`` on the local GPU. It is trained to answer "yes" or
    "no" to a (query, document) pair, and the relevance score is read straight
    off those two logits: ``sigmoid(logit_yes - logit_no)``. No generation, one
    forward pass per candidate. Loading it evicts the chat model
    (:mod:`temporal_video_search.gpu`), and the chat model evicts it back.

``vlm``
    The remote NIM vision model, judging one frame per candidate through the
    chat API. No VRAM, but a network round trip and a JSON contract to police.

The verdict is *blended* with retrieval rather than replacing it  -  retrieval
recall is trustworthy, a single judgement is not  -  and the blend runs on scores
relative to the top candidate, because a raw cosine (~0.2) and a fused RRF score
(~0.017) are not the same scale.
"""
from __future__ import annotations

import gc
import threading
import time
from typing import Any, Sequence

from PIL import Image

from temporal_video_search.config import get_config
from temporal_video_search.frames import load_frames, to_thumbnail
from temporal_video_search.llm import extract_json, get_client
from temporal_video_search.retrieval import VideoCandidate
from temporal_video_search.store import FrameIndex

#: The reranker was trained with this system line; it is part of the scoring
#: contract, not a prompt to improve.
JUDGE_SYSTEM = (
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
DEFAULT_INSTRUCTION = (
    "Given a description of a moment in a video, judge whether these frames are "
    "from that moment."
)

RERANK_SYSTEM = (
    "You are a video retrieval verifier. You look at candidate frames from "
    "different videos and judge which ones match the user's description. "
    "You answer with JSON only."
)

RERANK_PROMPT = """A user is looking for a specific moment in a video archive. Their description:

\"\"\"{query}\"\"\"

Below are {n} candidate frames, one per candidate video, in order. Frame i belongs to candidate {{i}}.

{listing}

For each candidate, judge how well the frame matches the description.

Return a JSON array with one object per candidate, in the same order:
- "candidate": the candidate number (1-based)
- "match": 0.0 to 1.0, how well this frame matches the description
- "reason": one short sentence in the user's language

JSON array only."""


# -- local cross-encoder --

class QwenVLReranker:
    """Lazy, evictable wrapper around Qwen3-VL-Reranker.

    Held as a module singleton because loading costs seconds and several
    searches in a row should pay that once; released again as soon as the chat
    model needs the card back.
    """

    def __init__(self, model_name: str | None = None):
        cfg = get_config()
        self.model_name = model_name or cfg.rerank_model
        self._model = None
        self._processor = None
        self._yes_id: int | None = None
        self._no_id: int | None = None
        self._lock = threading.RLock()
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        """Load the weights, evicting the chat model first. False on failure."""
        from temporal_video_search import gpu

        with self._lock:
            if self._model is not None:
                return True
            cfg = get_config()
            gpu.ensure_nvrtc()
            headroom = gpu.free_for(cfg.rerank_vram_gb, reason=self.model_name)
            if headroom.get("error"):
                self.load_error = headroom["error"]
                return False
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                processor = AutoProcessor.from_pretrained(self.model_name, padding_side="left")
                # The reranker is a VL causal LM: it is only ever run for one
                # forward pass, but it needs the vision tower attached.
                model = AutoModelForImageTextToText.from_pretrained(self.model_name, dtype=dtype)
                self._model = model.to(device).eval()
                self._processor = processor
                vocab = processor.tokenizer.get_vocab()
                self._yes_id, self._no_id = vocab["yes"], vocab["no"]
                self.load_error = None
            except Exception as exc:
                self._model = None
                self._processor = None
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False

            gpu.register_guest(f"reranker {self.model_name}", self.unload)
            return True

    def unload(self) -> bool:
        from temporal_video_search import gpu

        with self._lock:
            if self._model is None:
                return False
            self._model = None
            self._processor = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        gpu.unregister_guest(f"reranker {self.model_name}")
        return True

    def score(
        self,
        query: str,
        documents: Sequence[dict[str, Any]],
        instruction: str | None = None,
    ) -> list[float]:
        """Relevance in 0..1 for each ``{"text": str, "images": [PIL]}`` document."""
        import torch

        if not documents or not self.load():
            return []
        cfg = get_config()
        scores: list[float] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(documents), max(1, cfg.rerank_batch)):
                batch = documents[start : start + max(1, cfg.rerank_batch)]
                inputs = self._encode(query, batch, instruction or DEFAULT_INSTRUCTION)
                logits = self._model(**inputs).logits.float()
                # The verdict lives on the last *real* token. Which index that
                # is depends on the padding side, and getting it wrong reads a
                # pad position  -  scores that look plausible and rank nothing.
                mask = inputs["attention_mask"]
                last = mask.size(1) - 1 - mask.flip(1).argmax(dim=1)
                logits = logits[torch.arange(logits.size(0), device=logits.device), last]
                # The trained head is the yes/no contrast; a softmax over the
                # whole vocabulary would dilute it with unrelated tokens.
                margin = logits[:, self._yes_id] - logits[:, self._no_id]
                scores.extend(torch.sigmoid(margin).cpu().tolist())
        return scores

    def _encode(self, query: str, documents: Sequence[dict[str, Any]], instruction: str):
        conversations = [
            [
                {"role": "system", "content": [{"type": "text", "text": JUDGE_SYSTEM}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"<Instruct>: {instruction}"},
                        {"type": "text", "text": f"<Query>: {query}"},
                        {"type": "text", "text": "\n<Document>:"},
                        *[{"type": "image", "image": image} for image in document.get("images", [])],
                        {"type": "text", "text": document.get("text", "") or "NULL"},
                    ],
                },
            ]
            for document in documents
        ]
        inputs = self._processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        return inputs.to(self._model.device)


_RERANKER: QwenVLReranker | None = None
_RERANKER_LOCK = threading.Lock()


def get_reranker() -> QwenVLReranker:
    global _RERANKER
    with _RERANKER_LOCK:
        if _RERANKER is None:
            _RERANKER = QwenVLReranker()
        return _RERANKER


def unload_reranker() -> bool:
    with _RERANKER_LOCK:
        return _RERANKER.unload() if _RERANKER is not None else False


def reranker_status() -> dict[str, Any]:
    from temporal_video_search import gpu

    cfg = get_config()
    with _RERANKER_LOCK:
        instance = _RERANKER
    return {
        "backend": cfg.reranker,
        "model": cfg.rerank_model,
        "loaded": bool(instance and instance.loaded),
        "error": instance.load_error if instance else None,
        "gpu": gpu.status(),
    }


# -- candidate reranking --

def rerank_candidates(
    index: FrameIndex,
    query: str,
    candidates: list[VideoCandidate],
    baseline: float = 0.0,
    backend: str | None = None,
) -> dict[str, Any]:
    """Rescore ``candidates`` in place. Returns what the reranker did."""
    cfg = get_config()
    choice = (backend or cfg.reranker or "off").lower()
    if choice == "off" or not candidates:
        return {"applied": False, "backend": choice}

    started = time.time()
    if choice == "qwen":
        info = _qwen_rerank(index, query, candidates, baseline)
        if info.get("applied") or info.get("fatal"):
            info["elapsed_s"] = round(time.time() - started, 2)
            return info
        # A missing checkpoint or an evicted GPU is not a reason to return
        # unreranked results when a remote model is available.
        fallback = _vlm_rerank(index, query, candidates, baseline)
        fallback["fell_back_from"] = "qwen"
        fallback["error"] = fallback.get("error") or info.get("error")
        fallback["elapsed_s"] = round(time.time() - started, 2)
        return fallback

    info = _vlm_rerank(index, query, candidates, baseline)
    info["elapsed_s"] = round(time.time() - started, 2)
    return info


def _documents_for(
    index: FrameIndex, candidates: list[VideoCandidate], frames_per_candidate: int, max_px: int
) -> list[dict[str, Any]]:
    """One multi-image document per candidate: its best frames, downscaled."""
    documents: list[dict[str, Any]] = []
    for candidate in candidates:
        wanted = [candidate.best_frame_idx]
        for frame in candidate.frames:
            if len(wanted) >= max(1, frames_per_candidate):
                break
            if frame["frame_idx"] not in wanted:
                wanted.append(int(frame["frame_idx"]))
        images = load_frames(index, candidate.video_id, candidate.path, wanted)
        ordered = [to_thumbnail(images[idx], max_px) for idx in sorted(images)]
        text = candidate.name
        if candidate.objects:
            text = f"{text}  -  objects: {', '.join(candidate.objects[:8])}"
        documents.append({"images": ordered, "text": text, "candidate": candidate})
    return documents


def _blend(candidate: VideoCandidate, match: float, baseline: float, weight: float) -> None:
    """Mix a 0..1 verdict into a retrieval score of unknown scale."""
    relative = candidate.score / baseline if baseline > 0 else 1.0
    candidate.score = (baseline or 1.0) * ((1.0 - weight) * relative + weight * match)


def _qwen_rerank(
    index: FrameIndex, query: str, candidates: list[VideoCandidate], baseline: float
) -> dict[str, Any]:
    cfg = get_config()
    reranker = get_reranker()
    if not reranker.load():
        return {"applied": False, "backend": "qwen", "error": reranker.load_error}

    documents = [
        document
        for document in _documents_for(index, candidates, cfg.rerank_frames, cfg.rerank_image_px)
        if document["images"]
    ]
    if not documents:
        return {"applied": False, "backend": "qwen", "error": "no frames could be loaded"}

    try:
        scores = reranker.score(query, documents)
    except Exception as exc:
        # An OOM here means the card is genuinely too full; drop the weights so
        # the next search is not doomed to repeat it.
        reranker.unload()
        return {"applied": False, "backend": "qwen", "error": f"{type(exc).__name__}: {exc}"}
    if len(scores) != len(documents):
        return {"applied": False, "backend": "qwen", "error": "reranker returned the wrong count"}

    judgements: list[dict[str, Any]] = []
    for document, match in zip(documents, scores):
        candidate: VideoCandidate = document["candidate"]
        match = float(min(1.0, max(0.0, match)))
        candidate.rerank_score = match
        _blend(candidate, match, baseline, cfg.rerank_weight)
        judgements.append(
            {
                "video_id": candidate.video_id,
                "file_name": candidate.name,
                "match": round(match, 3),
                "frames": len(document["images"]),
            }
        )
    judgements.sort(key=lambda item: item["match"], reverse=True)
    return {
        "applied": True,
        "backend": "qwen",
        "model": cfg.rerank_model,
        "judged": len(judgements),
        "judgements": judgements,
    }


def _vlm_rerank(
    index: FrameIndex, query: str, candidates: list[VideoCandidate], baseline: float
) -> dict[str, Any]:
    """Ask the remote vision model to score one frame per candidate."""
    cfg = get_config()
    images: list[Image.Image] = []
    kept: list[VideoCandidate] = []
    for candidate in candidates:
        frame = load_frames(
            index, candidate.video_id, candidate.path, [candidate.best_frame_idx]
        ).get(candidate.best_frame_idx)
        if frame is not None:
            images.append(frame)
            kept.append(candidate)
    if not images:
        return {"applied": False, "backend": "vlm", "error": "no frames could be decoded"}

    # One frame per candidate, and the prompt numbers them, so drop whole
    # candidates to fit the budget rather than letting the client thin images
    # out from under the numbering.
    if len(images) > cfg.vision_max_images:
        images, kept = images[: cfg.vision_max_images], kept[: cfg.vision_max_images]

    listing = "\n".join(
        f"Candidate {position}: file \"{candidate.name}\", frame {candidate.best_frame_idx} "
        f"(t={candidate.best_timestamp:.1f}s)"
        for position, candidate in enumerate(kept, start=1)
    )
    try:
        reply = get_client().vision(
            RERANK_PROMPT.format(query=query, n=len(images), listing=listing),
            images,
            system=RERANK_SYSTEM,
            max_tokens=120 * len(images) + 200,
            temperature=0.1,
        )
    except Exception as exc:
        return {"applied": False, "backend": "vlm", "error": f"{type(exc).__name__}: {exc}"}

    data = extract_json(reply)
    if not isinstance(data, list):
        return {
            "applied": False,
            "backend": "vlm",
            "error": "verifier did not return JSON",
            "raw": reply[:400],
        }

    judgements: list[dict[str, Any]] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        try:
            position = int(entry.get("candidate", 0))
        except (TypeError, ValueError):
            continue
        if not 1 <= position <= len(kept):
            continue
        try:
            match = float(entry.get("match", 0.0))
        except (TypeError, ValueError):
            match = 0.0
        match = min(1.0, max(0.0, match))
        candidate = kept[position - 1]
        candidate.rerank_score = match
        _blend(candidate, match, baseline, cfg.rerank_weight)
        judgements.append(
            {
                "video_id": candidate.video_id,
                "file_name": candidate.name,
                "match": round(match, 3),
                "reason": str(entry.get("reason", ""))[:300],
            }
        )
    if not judgements:
        return {"applied": False, "backend": "vlm", "error": "no usable judgements"}
    return {"applied": True, "backend": "vlm", "judged": len(judgements), "judgements": judgements}
