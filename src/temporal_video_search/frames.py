"""Video discovery, frame sampling and single-frame extraction.

The unit of retrieval in Vision Center is a *frame index*  -  the absolute index
of the frame inside the source video, which is what every Search mode reports
back. Timestamps are derived from it (``frame_idx / fps``) rather than the
other way around, so the number shown in the UI always addresses a real frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import cv2
import numpy as np
from PIL import Image

from temporal_video_search.config import VIDEO_EXTS

if TYPE_CHECKING:  # avoids pulling FAISS in for the pure frame-handling paths
    from temporal_video_search.store import FrameIndex


@dataclass
class VideoInfo:
    path: Path
    name: str
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int
    size_bytes: int
    mtime: float


@dataclass
class SampledFrame:
    frame_idx: int
    timestamp: float
    image: Image.Image


def find_videos(folder: str | Path, recursive: bool = True) -> list[Path]:
    """All video files under ``folder`` (and its subfolders when recursive)."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def probe(video_path: str | Path) -> VideoInfo:
    """Read container metadata without decoding the whole file."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    stat = path.stat()
    return VideoInfo(
        path=path,
        name=path.name,
        fps=fps,
        frame_count=frame_count,
        duration=frame_count / fps if frame_count else 0.0,
        width=width,
        height=height,
        size_bytes=stat.st_size,
        mtime=stat.st_mtime,
    )


def _signature(bgr: np.ndarray) -> np.ndarray:
    """Tiny grayscale fingerprint used to drop near-duplicate frames cheaply."""
    small = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    gray -= gray.mean()
    norm = float(np.linalg.norm(gray))
    return gray / norm if norm > 1e-6 else gray


def sample_frames(
    video_path: str | Path,
    fps: float = 1.0,
    dedup_threshold: float = 0.985,
    max_frames: int = 6000,
) -> Iterator[SampledFrame]:
    """Yield frames at ``fps``, skipping ones nearly identical to the last kept.

    Dedup keeps static shots (slates, talking heads holding still) from
    flooding the index while never dropping a visual change, which is what both
    KIS and TRAKE depend on.
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(native_fps) or native_fps <= 0:
        native_fps = 25.0
    step = max(1, round(native_fps / max(fps, 1e-3)))

    previous: np.ndarray | None = None
    kept = 0
    index = 0
    try:
        while kept < max_frames:
            # grab() advances without decoding; only wanted frames are decoded,
            # which is most of the cost on a long 720p file.
            if not cap.grab():
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                signature = _signature(frame)
                if previous is None or float(signature @ previous) < dedup_threshold:
                    previous = signature
                    kept += 1
                    yield SampledFrame(
                        frame_idx=index,
                        timestamp=index / native_fps,
                        image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                    )
            index += 1
    finally:
        cap.release()


def extract_frame(video_path: str | Path, frame_idx: int) -> Image.Image | None:
    """Decode one frame by absolute index (used for thumbnails and VLM input)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, frame = cap.read()
        if not ok:
            # Seeking past a damaged tail: fall back to the first frame.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok:
                return None
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def extract_frames(video_path: str | Path, frame_indices: list[int]) -> dict[int, Image.Image]:
    """Decode several frames from one open handle, in ascending order."""
    result: dict[int, Image.Image] = {}
    if not frame_indices:
        return result
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return result
    try:
        for idx in sorted(set(int(i) for i in frame_indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
            ok, frame = cap.read()
            if ok:
                result[idx] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return result


def load_frames(
    index: "FrameIndex",
    video_id: str,
    video_path: str | Path,
    frame_indices: list[int],
) -> dict[int, Image.Image]:
    """Frames as images, preferring extracted keyframes over decoding the video.

    On an imported keyframe corpus the pixels are already JPEGs on disk, so
    re-ranking and VQA never touch the mp4  -  which also keeps those modes
    working when only the keyframes were downloaded. A requested index that is
    not itself a keyframe (context windows ask for ``best +/- 4s``) resolves to
    the nearest keyframe, since that is the closest the corpus can show.
    """
    wanted = sorted({int(i) for i in frame_indices})
    if not wanted:
        return {}

    images: dict[int, Image.Image] = {}
    exact = index.keyframe_paths(video_id, wanted)
    keyframe_corpus = bool(exact) or bool(index.get_meta("keyframes", False))
    missing: list[int] = []
    for idx in wanted:
        path = exact.get(idx) or (index.nearest_keyframe(video_id, idx) if keyframe_corpus else None)
        image = _open_image(path) if path else None
        if image is not None:
            images[idx] = image
        else:
            missing.append(idx)

    if missing and Path(video_path).is_file():
        images.update(extract_frames(video_path, missing))
    return images


def _open_image(path: str | Path) -> Image.Image | None:
    try:
        with Image.open(path) as handle:
            return handle.convert("RGB")
    except (OSError, ValueError):
        return None


def to_thumbnail(image: Image.Image, width: int = 320) -> Image.Image:
    if image.width <= width:
        return image
    height = max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.LANCZOS)
