"""Language-model access for Vision Center.

Two jobs, two models:

* **text**  -  rewrite a Vietnamese query into short English visual phrases that
  land well in the SigLIP space. Small and fast; this runs on every search.
* **vision**  -  read the retrieved frames and answer (VQA) or verify (TRAKE).
  Multi-image capable.

Provider ``nvidia`` (default) calls the NIM OpenAI-compatible endpoint;
provider ``local`` runs a Qwen2-VL 2B checkpoint on the local GPU for offline
use. Both expose the same two methods.
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from typing import Any, Sequence

import requests
from PIL import Image

from temporal_video_search.config import get_config


class LLMError(RuntimeError):
    pass


#: Above this, the NIM vision models tile one frame into several sub-images and
#: the request blows their image-token limit (measured: 6 frames at 744px were
#: rejected at 13824 image tokens; the same 6 at 512px are accepted).
_MAX_IMAGE_SIDE = 512
#: Roughly what one 512px-max-side frame costs after tiling.
_TOKENS_PER_IMAGE = 1100
_IMAGE_TOKEN_BUDGET = 9000


def fit_images(
    images: Sequence[Image.Image],
    max_images: int,
    budget: int = _IMAGE_TOKEN_BUDGET,
    max_side: int = _MAX_IMAGE_SIDE,
) -> tuple[list[Image.Image], int]:
    """Choose how many frames to send and at what size, to fit the context.

    Vision models reject a request outright when the images overflow their
    image-token limit, so the budget is enforced here rather than hoped for by
    callers. Too many frames are thinned evenly, always keeping the first and
    last  -  for TRAKE and VQA the ends of the window carry the most information.
    """
    frames = list(images)
    if not frames:
        return [], max_side
    if len(frames) > max_images:
        step = (len(frames) - 1) / (max_images - 1) if max_images > 1 else 0
        frames = [frames[min(len(frames) - 1, round(i * step))] for i in range(max_images)]

    per_image = budget / len(frames)
    scale = min(1.0, (per_image / _TOKENS_PER_IMAGE) ** 0.5)  # tokens proportional to  area
    return frames, max(256, int(max_side * scale))


def encode_image(image: Image.Image, max_side: int = 768, quality: int = 82) -> str:
    """JPEG data URI, downscaled  -  frames are evidence, not artwork."""
    img = image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model reply, or return None."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


class NvidiaClient:
    """Minimal OpenAI-compatible chat client with retry on transient failures."""

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self._session = requests.Session()

    def _post(self, payload: dict[str, Any], timeout: float, retries: int = 3) -> dict[str, Any]:
        """POST one completion.

        A cold NIM model can take minutes to answer its first request, so a
        timeout is *not* retried  -  the caller is expected to fail over to
        another model instead of waiting out the same stall again. Only
        genuinely transient statuses (429/5xx) are retried.
        """
        headers = {
            "Authorization": f"Bearer {self.cfg.llm_api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                response = self._session.post(
                    self.cfg.llm_base_url, headers=headers, json=payload, timeout=timeout
                )
                if response.status_code == 200:
                    return response.json()
                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = LLMError(f"HTTP {response.status_code}: {response.text[:200]}")
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
            except requests.Timeout as exc:
                raise LLMError(f"{payload.get('model')} timed out after {timeout:.0f}s") from exc
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"LLM request failed after retries: {last_error}")

    @staticmethod
    def _content_of(data: dict[str, Any]) -> str:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError):
            return ""
        return (message.get("content") or message.get("reasoning_content") or "").strip()

    def text(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        model: str | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        data = self._post(
            {
                "model": model or self.cfg.text_model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=min(self.cfg.llm_timeout_s, 60.0),
        )
        return self._content_of(data)

    def vision(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        system: str | None = None,
        max_tokens: int = 768,
        temperature: float = 0.2,
        model: str | None = None,
        max_images: int | None = None,
    ) -> str:
        # Callers that name specific frames in the prompt must fit the list
        # themselves (see vqa/trake) so the prompt and the images stay in sync;
        # this is the backstop for everyone else.
        fitted, max_side = fit_images(images, max_images or self.cfg.vision_max_images)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image in fitted:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image, max_side=max_side)}"},
                }
            )
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        models = [model or self.cfg.vision_model]
        if self.cfg.vision_fallback_model and self.cfg.vision_fallback_model not in models:
            models.append(self.cfg.vision_fallback_model)

        last_error: Exception | None = None
        for candidate in models:
            try:
                data = self._post(
                    {
                        "model": candidate,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=self.cfg.vision_timeout_s,
                    # One shot per model: the fallback model is the retry.
                    retries=1,
                )
                return self._content_of(data)
            except Exception as exc:
                last_error = exc
        raise LLMError(f"Vision request failed: {last_error}")


class LocalQwenClient:
    """Offline provider: Qwen2-VL 2B for both text and vision turns."""

    def __init__(self, config=None):
        self.cfg = config or get_config()
        self._model = None
        self._processor = None
        self._lock = threading.RLock()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            device = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            self._model = (
                AutoModelForImageTextToText.from_pretrained(self.cfg.local_vlm, dtype=dtype)
                .to(device)
                .eval()
            )
            self._processor = AutoProcessor.from_pretrained(self.cfg.local_vlm)
            self._device = device

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate(self, messages: list[dict[str, Any]], images: list[Image.Image], max_tokens: int) -> str:
        import torch

        self._load()
        with self._lock:
            prompt = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[prompt], images=images or None, return_tensors="pt", padding=True
            ).to(self._device)
            with torch.inference_mode():
                generated = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            trimmed = generated[0][inputs["input_ids"].shape[1] :]
            return self._processor.decode(trimmed, skip_special_tokens=True).strip()

    def text(self, prompt: str, system: str | None = None, max_tokens: int = 512, **_: Any) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        return self._generate(messages, [], max_tokens)

    def vision(
        self,
        prompt: str,
        images: Sequence[Image.Image],
        system: str | None = None,
        max_tokens: int = 768,
        **_: Any,
    ) -> str:
        pil = [im.convert("RGB") for im in images]
        content: list[dict[str, Any]] = [{"type": "image"} for _ in pil]
        content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        return self._generate(messages, pil, max_tokens)


_CLIENT: Any = None
_CLIENT_LOCK = threading.Lock()


def get_client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            cfg = get_config()
            _CLIENT = LocalQwenClient(cfg) if cfg.llm_provider == "local" else NvidiaClient(cfg)
        return _CLIENT


def reset_client() -> None:
    """Drop the cached client so a provider/config change takes effect."""
    global _CLIENT
    with _CLIENT_LOCK:
        _CLIENT = None
