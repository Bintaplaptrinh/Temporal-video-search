"""Runtime configuration for Temporal Video Search.

Every knob can be overridden with an environment variable so the pipeline can
be retuned (smaller model, denser frame sampling, different LLM) without
touching code. Values are read from the process environment, which a `.env`
file at the project root is loaded into at import time (see `load_dotenv`
below)  -  copy `.env.sample` to `.env` and fill in real values there.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# src/temporal_video_search/config.py -> project root is three levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Loads variables from a `.env` file at the project root, if one exists.
# Variables already set in the environment are never overridden.
load_dotenv(PROJECT_ROOT / ".env")

# NVIDIA NIM (OpenAI-compatible) endpoint used for query rewriting and for the
# vision-language model behind VQA / TRAKE verification.
DEFAULT_LLM_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# Text model: only used for short query-rewriting turns, so latency matters far
# more than raw capability.
DEFAULT_TEXT_MODEL = "meta/llama-3.1-8b-instruct"
# Vision model: reads sampled frames and answers/verifies. Multi-image capable.
DEFAULT_VISION_MODEL = "nvidia/nemotron-nano-12b-v2-vl"
DEFAULT_VISION_FALLBACK_MODEL = "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"

# Local cross-encoder reranker: scores (query, frames) pairs directly instead of
# asking a remote VLM to judge them. Runs on the same GPU as the chat model, so
# the pipeline evicts the chat weights before loading it (see gpu.py).
DEFAULT_RERANK_MODEL = "Qwen/Qwen3-VL-Reranker-2B"

# Local (offline) alternative, loaded only when provider == "local".
DEFAULT_LOCAL_VLM = "Qwen/Qwen2-VL-2B-Instruct"

# -- AIC-25 corpus (pre-computed CLIP features + keyframes + detections) --
# The batch ships one .npy of CLIP ViT-B/32 vectors per video, a CSV mapping
# each vector row to an absolute frame index, the extracted keyframe JPEGs, and
# per-keyframe Open Images detections. Importing that is far better than
# re-embedding the mp4s: the vectors are the ones the benchmark was built on.
DEFAULT_AIC_ROOT = "/mnt/new-volume/aichangellenge"
#: The checkpoint the shipped features come from  -  verified by re-embedding
#: keyframes and matching the stored vectors (cosine roughly 0.999).
AIC_EMBED_MODEL = "openai/clip-vit-base-patch32"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".flv"}

#: prefix every environment variable this project reads is namespaced under
ENV_PREFIX = "TVS_"


def _env_str(key: str, default: str) -> str:
    value = os.environ.get(key, "").strip()
    return value or default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ[ENV_PREFIX + key])
    except (KeyError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ[ENV_PREFIX + key])
    except (KeyError, ValueError):
        return default


@dataclass
class SearchConfig:
    # -- embedding model --
    embed_model: str = field(
        default_factory=lambda: _env_str("TVS_EMBED_MODEL", "google/siglip2-base-patch16-224")
    )
    embed_batch_size: int = field(default_factory=lambda: _env_int("EMBED_BATCH", 32))
    device: str | None = field(default_factory=lambda: os.environ.get("TVS_DEVICE") or None)

    # -- frame sampling --
    fps: float = field(default_factory=lambda: _env_float("FPS", 1.0))
    #: skip a sampled frame when it is near-identical to the last kept one
    dedup_threshold: float = field(default_factory=lambda: _env_float("DEDUP", 0.985))
    max_frames_per_video: int = field(default_factory=lambda: _env_int("MAX_FRAMES", 6000))
    thumbnail_width: int = field(default_factory=lambda: _env_int("THUMB_WIDTH", 320))

    # -- scan estimate --
    # Used only by the pre-scan survey, to tell the user what a scan is about
    # to cost before it starts. Rough by design: a survey may not load a model
    # or decode a frame, or it would cost as much as the scan it is estimating.
    #: share of sampled frames expected to survive dedup. Measured around 0.8
    #: on mixed footage; a corpus of static talking heads keeps far fewer.
    scan_keep_ratio: float = field(default_factory=lambda: _env_float("SCAN_KEEP_RATIO", 0.8))
    #: seconds of video walked per wall-clock second. Sampling grabs every
    #: frame but decodes only the wanted ones, so this is much faster than
    #: playback and scales with duration rather than with kept frames.
    scan_decode_rate: float = field(default_factory=lambda: _env_float("SCAN_DECODE_RATE", 60.0))
    #: frames embedded per second, per device class
    scan_embed_rate_gpu: float = field(default_factory=lambda: _env_float("SCAN_EMBED_RATE_GPU", 40.0))
    scan_embed_rate_cpu: float = field(default_factory=lambda: _env_float("SCAN_EMBED_RATE_CPU", 5.0))

    # -- vector index --
    #: "auto" builds HNSW once a collection is large enough to need it, "hnsw"
    #: and "flat" force one or the other. Flat is exact but linear: at 177k
    #: frames x 6 query variants a search is 0.5 GFLOP, which is the difference
    #: between an interactive and a sluggish search box.
    ann: str = field(default_factory=lambda: _env_str("TVS_ANN", "auto").lower())
    #: frame count above which "auto" chooses HNSW
    ann_min_frames: int = field(default_factory=lambda: _env_int("ANN_MIN_FRAMES", 20000))
    #: graph degree; 32 is the usual accuracy/memory knee for 512-d vectors
    hnsw_m: int = field(default_factory=lambda: _env_int("HNSW_M", 32))
    hnsw_ef_construction: int = field(default_factory=lambda: _env_int("HNSW_EF_CONSTRUCTION", 200))
    #: search-time beam. Must exceed the k asked for, or recall collapses.
    hnsw_ef_search: int = field(default_factory=lambda: _env_int("HNSW_EF_SEARCH", 256))

    # -- retrieval --
    recall_frames: int = field(default_factory=lambda: _env_int("RECALL", 800))
    #: a video's score is its best frame plus a bonus for supporting frames
    support_weight: float = field(default_factory=lambda: _env_float("SUPPORT_WEIGHT", 0.12))
    support_frames: int = field(default_factory=lambda: _env_int("SUPPORT_FRAMES", 4))
    #: weight of the speech channel in RRF fusion. >1 because most Known-Item
    #: queries paraphrase narration, and the transcript is in the same language
    #: as the query while the visual channel has to go through translation.
    audio_weight: float = field(default_factory=lambda: _env_float("AUDIO_WEIGHT", 1.3))
    stt_model: str = field(default_factory=lambda: _env_str("TVS_STT_MODEL", "vinai/PhoWhisper-base"))

    # -- temporal scoring --
    #: videos taken from ANN recall into exact per-video temporal scoring
    temporal_candidates: int = field(default_factory=lambda: _env_int("TEMPORAL_CANDIDATES", 60))
    #: a moment is a run of keyframes no further apart than this
    cluster_gap_s: float = field(default_factory=lambda: _env_float("CLUSTER_GAP", 12.0))
    #: sliding window over a video's keyframes, in seconds
    window_s: float = field(default_factory=lambda: _env_float("WINDOW", 12.0))
    window_stride_s: float = field(default_factory=lambda: _env_float("WINDOW_STRIDE", 4.0))
    #: frames averaged into a window's support term, after its peak frame
    window_support: int = field(default_factory=lambda: _env_int("WINDOW_SUPPORT", 3))
    #: how much of a window's score comes from supporting frames rather than
    #: its peak. A real match holds the scene; a single frame is often a fluke.
    window_support_weight: float = field(default_factory=lambda: _env_float("WINDOW_SUPPORT_WEIGHT", 0.25))
    #: how much a multi-step query is penalised when its steps only match out
    #: of order  -  the gap between the free and the ordered assignment
    order_weight: float = field(default_factory=lambda: _env_float("ORDER_WEIGHT", 0.5))
    #: longest gap allowed between consecutive steps of one query. "then" means
    #: soon after; without a bound the alignment happily pairs a shot at 3:20
    #: with one twelve minutes later and calls it a sequence.
    max_step_gap_s: float = field(default_factory=lambda: _env_float("MAX_STEP_GAP", 120.0))

    # -- reranking --
    #: "qwen" = local Qwen3-VL cross-encoder, "vlm" = remote NIM vision model,
    #: "off" = retrieval order only
    reranker: str = field(default_factory=lambda: _env_str("TVS_RERANKER", "qwen").lower())
    rerank_model: str = field(
        default_factory=lambda: _env_str("TVS_RERANK_MODEL", DEFAULT_RERANK_MODEL)
    )
    #: frames shown to the reranker per candidate video
    rerank_frames: int = field(default_factory=lambda: _env_int("RERANK_FRAMES", 3))
    #: longest edge of a frame handed to the reranker. The VL tower bills by
    #: pixels: 448px is ~200 visual tokens, and 3 frames x 8 candidates at that
    #: size fit an RTX 3060 alongside nothing else.
    rerank_image_px: int = field(default_factory=lambda: _env_int("RERANK_IMAGE_PX", 448))
    rerank_batch: int = field(default_factory=lambda: _env_int("RERANK_BATCH", 2))
    #: how much the reranker moves the final order, blended on relative scores
    rerank_weight: float = field(default_factory=lambda: _env_float("RERANK_WEIGHT", 0.35))
    #: free this much VRAM (GiB) before loading the reranker, by evicting the
    #: chat model. 2B in bf16 is ~4.4 GiB of weights plus activations.
    rerank_vram_gb: float = field(default_factory=lambda: _env_float("RERANK_VRAM", 6.5))

    # -- language models --
    llm_provider: str = field(default_factory=lambda: _env_str("TVS_PROVIDER", "nvidia"))
    llm_base_url: str = field(default_factory=lambda: _env_str("TVS_LLM_URL", DEFAULT_LLM_BASE_URL))
    #: NIM / OpenAI-compatible API key. Required for the "nvidia" provider; see
    #: .env.sample. Left empty rather than defaulting to a real secret.
    llm_api_key: str = field(
        default_factory=lambda: _env_str("TVS_API_KEY", os.environ.get("NVIDIA_API_KEY", ""))
    )
    text_model: str = field(default_factory=lambda: _env_str("TVS_TEXT_MODEL", DEFAULT_TEXT_MODEL))
    vision_model: str = field(default_factory=lambda: _env_str("TVS_VLM", DEFAULT_VISION_MODEL))
    vision_fallback_model: str = field(
        default_factory=lambda: _env_str("TVS_VLM_FALLBACK", DEFAULT_VISION_FALLBACK_MODEL)
    )
    local_vlm: str = field(default_factory=lambda: _env_str("TVS_LOCAL_VLM", DEFAULT_LOCAL_VLM))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 60.0))
    #: vision turns carry images and may hit a cold model  -  but not forever,
    #: since exceeding this fails over to the fallback vision model.
    vision_timeout_s: float = field(default_factory=lambda: _env_float("VISION_TIMEOUT", 75.0))
    #: hard cap on frames per vision call  -  more than this overflows the
    #: model's context and the request is rejected, not truncated
    vision_max_images: int = field(default_factory=lambda: _env_int("MAX_IMAGES", 6))

    # -- AIC corpus --
    aic_root: Path = field(
        default_factory=lambda: Path(_env_str("TVS_AIC_ROOT", DEFAULT_AIC_ROOT))
    )
    #: sub-paths inside the corpus root; each may be overridden on its own for a
    #: differently laid-out batch
    aic_features_dir: str = field(
        default_factory=lambda: _env_str(
            "TVS_AIC_FEATURES", "clip-features-32-aic25-b1/clip-features-32"
        )
    )
    aic_map_dir: str = field(
        default_factory=lambda: _env_str("TVS_AIC_MAP", "map-keyframes-aic25-b1/map-keyframes")
    )
    aic_objects_dir: str = field(
        default_factory=lambda: _env_str("TVS_AIC_OBJECTS", "objects-aic25-b1/objects")
    )
    #: glob (relative to the root) for the extracted keyframe folders
    aic_keyframes_glob: str = field(
        default_factory=lambda: _env_str("TVS_AIC_KEYFRAMES", "Keyframes_*/keyframes/*")
    )
    aic_videos_glob: str = field(
        default_factory=lambda: _env_str("TVS_AIC_VIDEOS", "Videos_*/video/*")
    )
    aic_collection: str = field(
        default_factory=lambda: _env_str("TVS_AIC_COLLECTION", "aic25-b1")
    )
    #: a detection below this confidence says more about the detector than the
    #: frame, and only dilutes the BM25 label text
    aic_object_min_score: float = field(default_factory=lambda: _env_float("AIC_OBJ_SCORE", 0.25))
    #: distinct entity names kept per keyframe, best-scoring first
    aic_object_top_k: int = field(default_factory=lambda: _env_int("AIC_OBJ_TOPK", 12))
    #: weight of the object channel in RRF fusion. Below the speech weight: the
    #: labels are a coarse Open Images vocabulary, useful for confirming a scene
    #: the visual channel already found, weak evidence on their own.
    object_weight: float = field(default_factory=lambda: _env_float("OBJECT_WEIGHT", 0.6))

    # -- storage --
    index_root: Path = field(
        default_factory=lambda: Path(
            _env_str("TVS_INDEX_ROOT", str(PROJECT_ROOT / "data" / "index"))
        )
    )

    def __post_init__(self) -> None:
        self.aic_root = Path(self.aic_root).expanduser()
        self.index_root = Path(self.index_root)
        self.index_root.mkdir(parents=True, exist_ok=True)


_CONFIG: SearchConfig | None = None


def get_config() -> SearchConfig:
    """Process-wide config singleton."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = SearchConfig()
    return _CONFIG
