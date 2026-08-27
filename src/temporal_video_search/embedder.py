"""Text/image embedders  -  the shared space every Search mode queries.

The default is SigLIP 2 rather than the original CLIP because its text tower is
multilingual: Vietnamese queries land in roughly the right place even before
the LLM rewrite in :mod:`temporal_video_search.query` sharpens them.

A collection can nevertheless live in a *different* space: an imported corpus
that ships pre-computed CLIP ViT-B/32 vectors (see :mod:`temporal_video_search.aic`)
can only be queried by the same CLIP text tower that produced them. So
embedders are cached per checkpoint and a search resolves its embedder from the
collection's ``embed_model`` metadata, never from the global default.

Weights are loaded lazily and can be released again (``unload``) so Vision
Center does not permanently hold VRAM that the chat model needs.
"""
from __future__ import annotations

import gc
import threading
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image

from temporal_video_search.config import get_config

#: SigLIP was trained with a fixed 64-token text window and its tower expects
#: every sequence padded to it; CLIP uses its own 77-token limit and ordinary
#: batch padding. Getting this wrong silently degrades the text vectors.
_SIGLIP_TEXT_LEN = 64
_CLIP_TEXT_LEN = 77


def _as_tensor(output: Any) -> torch.Tensor:
    """transformers >=5 returns a ModelOutput here; older versions a tensor."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("pooler_output", "image_embeds", "text_embeds", "last_hidden_state"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"Cannot read features from {type(output).__name__}")


class TextImageEmbedder:
    """Thread-safe lazy wrapper around one SigLIP / CLIP checkpoint."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        cfg = get_config()
        self.model_name = model_name or cfg.embed_model
        self.device = device or cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = cfg.embed_batch_size
        self._model = None
        self._processor = None
        self._lock = threading.RLock()
        self.is_siglip = "siglip" in self.model_name.lower()

    # -- lifecycle --

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoModel, AutoProcessor

            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            model = AutoModel.from_pretrained(self.model_name, dtype=dtype)
            self._model = model.to(self.device).eval()
            self._processor = AutoProcessor.from_pretrained(self.model_name)

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @property
    def dim(self) -> int:
        self.load()
        config = self._model.config
        projection = getattr(config, "projection_dim", None)
        if isinstance(projection, int) and projection > 0:
            return projection
        return int(config.text_config.hidden_size)

    # -- embedding --

    @torch.inference_mode()
    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """L2-normalised image embeddings, shape (len(images), dim)."""
        self.load()
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with self._lock:
            for start in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[start : start + self.batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                feats = _as_tensor(self._model.get_image_features(**inputs))
                chunks.append(feats.float().cpu().numpy())
        return _normalize(np.concatenate(chunks, axis=0))

    @torch.inference_mode()
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised text embeddings, shape (len(texts), dim)."""
        self.load()
        texts = [t for t in texts if t and t.strip()]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            inputs = self._processor(
                text=list(texts),
                padding="max_length" if self.is_siglip else True,
                truncation=True,
                max_length=_SIGLIP_TEXT_LEN if self.is_siglip else _CLIP_TEXT_LEN,
                return_tensors="pt",
            ).to(self.device)
            feats = _as_tensor(self._model.get_text_features(**inputs))
        return _normalize(feats.float().cpu().numpy())


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return matrix / norms


#: One embedder per checkpoint. Indexing and search must use the same vector
#: space, so the cache is keyed by model name rather than being a singleton.
_EMBEDDERS: dict[str, TextImageEmbedder] = {}
_EMBEDDER_LOCK = threading.Lock()


def get_embedder(model_name: str | None = None) -> TextImageEmbedder:
    """Shared embedder for ``model_name`` (default: the configured one)."""
    name = model_name or get_config().embed_model
    with _EMBEDDER_LOCK:
        embedder = _EMBEDDERS.get(name)
        if embedder is None:
            embedder = TextImageEmbedder(name)
            _EMBEDDERS[name] = embedder
        return embedder


def embedder_for(index: Any) -> TextImageEmbedder:
    """The embedder a collection was built with.

    An imported CLIP corpus and a locally scanned SigLIP folder are different
    spaces; querying one with the other's text tower returns confident nonsense,
    so the collection's own ``embed_model`` decides.
    """
    try:
        model_name = index.get_meta("embed_model", "") or None
    except Exception:
        model_name = None
    return get_embedder(model_name)


def loaded_embedders() -> list[str]:
    with _EMBEDDER_LOCK:
        return [name for name, embedder in _EMBEDDERS.items() if embedder.loaded]


def embed_frames(frames: Iterable[Image.Image]) -> np.ndarray:
    return get_embedder().embed_images(list(frames))


#: Backwards-compatible alias  -  the class handled only SigLIP originally.
SiglipEmbedder = TextImageEmbedder
