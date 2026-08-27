"""Import the AIC-25 corpus: shipped CLIP features, keyframes and detections.

The batch under ``/mnt/new-volume/aichangellenge`` already contains everything a
retrieval index needs, per video ``L21_V001``:

``clip-features-32/L21_V001.npy``            (n_keyframes, 512) CLIP ViT-B/32
``map-keyframes/L21_V001.csv``               row ``n`` -> ``pts_time``/``frame_idx``
``Keyframes_L21/keyframes/L21_V001/001.jpg`` the keyframe image itself
``objects/L21_V001/001.json``                Open Images detections for it
``Videos_L21_a/video/L21_V001.mp4``          the source video

Importing beats re-scanning the mp4s for three reasons: the shipped vectors are
the ones the benchmark is defined against, keyframe extraction is already done
(no decoding at all), and the detections give a second, literal retrieval
channel  -  "find the frame with a lantern" is a label lookup, not a vibe.

The vectors are CLIP ViT-B/32, *not* the SigLIP space a folder scan produces,
so the collection records its own ``embed_model`` and every search resolves the
text tower from it (:func:`temporal_video_search.embedder.embedder_for`).
"""
from __future__ import annotations

import csv
import json
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from temporal_video_search import frames as frame_utils
from temporal_video_search import indexer
from temporal_video_search.config import AIC_EMBED_MODEL, get_config
from temporal_video_search.indexer import ScanJob
from temporal_video_search.store import FrameIndex, open_collection

#: dimensionality of the shipped clip-features-32 vectors
FEATURE_DIM = 512

#: The corpus holds ~180k detection files of a few KB each, and reading them is
#: pure I/O wait  -  a small thread pool cuts the import roughly threefold. More
#: than this makes it slower again on a spinning disk.
_OBJECT_WORKERS = 8


@dataclass
class VideoAssets:
    """Every file the corpus has for one video id."""

    video_id: str
    features: Path
    map_csv: Path
    keyframes: Path | None = None
    objects: Path | None = None
    video: Path | None = None

    @property
    def complete(self) -> bool:
        """Usable for indexing: vectors plus the frame mapping for them."""
        return self.features.is_file() and self.map_csv.is_file()


@dataclass
class KeyframeRow:
    n: int
    frame_idx: int
    timestamp: float
    fps: float


def corpus_paths(root: Path | None = None) -> dict[str, Path]:
    cfg = get_config()
    base = Path(root or cfg.aic_root).expanduser()
    return {
        "root": base,
        "features": base / cfg.aic_features_dir,
        "map": base / cfg.aic_map_dir,
        "objects": base / cfg.aic_objects_dir,
    }


def corpus_status(root: Path | None = None) -> dict[str, Any]:
    """What the corpus looks like on disk  -  drives the UI before any import."""
    cfg = get_config()
    paths = corpus_paths(root)
    assets = discover(root) if paths["features"].is_dir() else {}
    return {
        "root": str(paths["root"]),
        "exists": paths["root"].is_dir(),
        "collection": cfg.aic_collection,
        "embed_model": AIC_EMBED_MODEL,
        "paths": {
            key: {"path": str(value), "exists": value.is_dir()}
            for key, value in paths.items()
            if key != "root"
        },
        "videos": len(assets),
        "with_keyframes": sum(1 for a in assets.values() if a.keyframes),
        "with_objects": sum(1 for a in assets.values() if a.objects),
        "with_video": sum(1 for a in assets.values() if a.video),
    }


def discover(root: Path | None = None) -> dict[str, VideoAssets]:
    """Index the corpus layout: video id -> the files that belong to it.

    Keyframes and videos are spread over per-batch folders (``Keyframes_L26_a``,
    ``Videos_L26_c``), so they are globbed once here rather than guessed from
    the video id  -  the batch suffix is not derivable from the id.
    """
    cfg = get_config()
    paths = corpus_paths(root)
    base = paths["root"]

    keyframe_dirs = {p.name: p for p in base.glob(cfg.aic_keyframes_glob) if p.is_dir()}
    video_files = {p.stem: p for p in base.glob(cfg.aic_videos_glob) if p.is_file()}
    objects_root = paths["objects"]

    assets: dict[str, VideoAssets] = {}
    for feature_file in sorted(paths["features"].glob("*.npy")):
        video_id = feature_file.stem
        objects_dir = objects_root / video_id
        assets[video_id] = VideoAssets(
            video_id=video_id,
            features=feature_file,
            map_csv=paths["map"] / f"{video_id}.csv",
            keyframes=keyframe_dirs.get(video_id),
            objects=objects_dir if objects_dir.is_dir() else None,
            video=video_files.get(video_id),
        )
    return {vid: a for vid, a in assets.items() if a.complete}


def read_map(csv_path: Path) -> list[KeyframeRow]:
    """Parse a map-keyframes CSV: ``n,pts_time,fps,frame_idx``."""
    rows: list[KeyframeRow] = []
    with csv_path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            try:
                rows.append(
                    KeyframeRow(
                        n=int(record["n"]),
                        frame_idx=int(record["frame_idx"]),
                        timestamp=float(record["pts_time"]),
                        fps=float(record["fps"]) or 25.0,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def read_objects(path: Path, min_score: float, top_k: int) -> list[str]:
    """Distinct detected entities above ``min_score``, best-scoring first."""
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    entities = payload.get("detection_class_entities") or []
    scores = payload.get("detection_scores") or []
    labels: list[str] = []
    for entity, score in zip(entities, scores):
        try:
            if float(score) < min_score:
                # Scores arrive sorted, so the first miss ends the useful run.
                break
        except (TypeError, ValueError):
            continue
        name = str(entity).strip()
        if name and name not in labels:
            labels.append(name)
        if len(labels) >= top_k:
            break
    return labels


def _video_info(assets: VideoAssets, rows: list[KeyframeRow]) -> dict[str, Any]:
    """Metadata for the videos table, from the mp4 when it is present.

    The corpus is usable without the videos (keyframes carry the pixels), so a
    missing or unreadable file falls back to what the keyframe map already
    states: its fps, and the last mapped frame as the length.
    """
    fps = rows[0].fps if rows else 25.0
    last = rows[-1] if rows else None
    info: dict[str, Any] = {
        "path": str(assets.video) if assets.video else str(assets.keyframes or assets.features),
        "name": f"{assets.video_id}.mp4",
        "rel_path": assets.video_id,
        "fps": fps,
        "frame_count": (last.frame_idx + 1) if last else 0,
        "duration": last.timestamp if last else 0.0,
        "width": 0,
        "height": 0,
        "size_bytes": 0,
        "mtime": 0.0,
    }
    if assets.video and assets.video.is_file():
        try:
            probed = frame_utils.probe(assets.video)
            info.update(
                fps=probed.fps or fps,
                frame_count=probed.frame_count or info["frame_count"],
                duration=probed.duration or info["duration"],
                width=probed.width,
                height=probed.height,
                size_bytes=probed.size_bytes,
                mtime=probed.mtime,
            )
        except Exception:
            pass
    return info


def _load_features(path: Path, expected: int) -> np.ndarray:
    """Load one .npy as L2-normalised float32, trimmed to the mapped rows.

    Stored as float16; FAISS inner-product search needs float32, and the
    vectors are only *approximately* unit-length after that round trip, so they
    are renormalised  -  otherwise the score is not quite a cosine.
    """
    vectors = np.load(path).astype(np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2-D feature matrix, got {vectors.shape}")
    if expected and vectors.shape[0] != expected:
        # A mismatch means the mapping and the features disagree about how many
        # keyframes there are; the overlap is still exact, so keep it.
        vectors = vectors[:expected]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def import_corpus(
    root: str | Path | None = None,
    collection: str | None = None,
    with_objects: bool = True,
    force: bool = False,
    limit: int | None = None,
    job: ScanJob | None = None,
    on_progress: Callable[[ScanJob], None] | None = None,
) -> dict[str, Any]:
    """Build the collection from the corpus. Blocking; call from a worker."""
    cfg = get_config()
    paths = corpus_paths(Path(root) if root else None)
    if not paths["features"].is_dir():
        raise NotADirectoryError(f"No CLIP features at {paths['features']}")
    if not paths["map"].is_dir():
        raise NotADirectoryError(f"No keyframe map at {paths['map']}")

    name = collection or cfg.aic_collection
    if force:
        # FAISS is append-only, so a re-import would stack duplicate rows on top
        # of the old ones. A forced rebuild starts from an empty index.
        directory = cfg.index_root / name
        if directory.is_dir():
            shutil.rmtree(directory)

    assets = discover(paths["root"])
    ordered = sorted(assets.values(), key=lambda a: a.video_id)
    if limit:
        ordered = ordered[:limit]

    if job is not None:
        job.total_videos = len(ordered)
        job.status = "running"
        if on_progress:
            on_progress(job)

    index: FrameIndex = open_collection(name, dim=FEATURE_DIM)
    try:
        existing = {v["video_id"]: v for v in index.videos()}
        for asset in ordered:
            if job is not None and job._cancel.is_set():
                job.status = "cancelled"
                break
            if job is not None:
                job.current_video = asset.video_id
                if on_progress:
                    on_progress(job)

            prior = existing.get(asset.video_id)
            if prior is not None and int(prior["row_count"]) > 0:
                # Already imported. Vectors are static files, so unlike a folder
                # scan there is nothing to re-check  -  only `force` rebuilds.
                if job is not None:
                    job.skipped_videos += 1
                    job.processed_videos += 1
                    if on_progress:
                        on_progress(job)
                continue

            try:
                added = _import_one(index, asset, with_objects=with_objects, cfg=cfg)
            except Exception as exc:
                print(f"[warn] AIC import failed for {asset.video_id}: {exc}")
                added = 0
            if job is not None:
                job.indexed_frames += added
                job.processed_videos += 1
                if on_progress:
                    on_progress(job)

        index.set_meta("folder", str(paths["root"]))
        index.set_meta("source", "aic")
        index.set_meta("recursive", True)
        index.set_meta("fps", 0.0)  # keyframe corpus: sampling is not uniform
        index.set_meta("embed_model", AIC_EMBED_MODEL)
        index.set_meta("keyframes", True)
        index.set_meta("indexed_at", time.time())
        # 177k frames is far past the point where an exact scan per query
        # variant is the slowest part of a search.
        index.maybe_upgrade_ann()
        index.set_meta("ann", index.index_kind)
        index.save()
        stats = index.stats()
    finally:
        index.close()

    return {"collection": name, "folder": str(paths["root"]), **stats}


def _import_one(index: FrameIndex, asset: VideoAssets, with_objects: bool, cfg) -> int:
    rows = read_map(asset.map_csv)
    if not rows:
        return 0
    vectors = _load_features(asset.features, expected=len(rows))
    rows = rows[: vectors.shape[0]]
    if not rows:
        return 0

    # One directory listing beats one stat() per keyframe on a mounted volume.
    available = {p.name for p in asset.keyframes.iterdir()} if asset.keyframes else set()
    keyframe_paths: list[str | None] = [
        str(asset.keyframes / f"{row.n:03d}.jpg") if f"{row.n:03d}.jpg" in available else None
        for row in rows
    ]

    added = index.add_video(
        asset.video_id,
        _video_info(asset, rows),
        vectors,
        [row.frame_idx for row in rows],
        [row.timestamp for row in rows],
        keyframe_paths=keyframe_paths,
    )
    if added and with_objects and asset.objects:
        _import_objects(index, asset, rows, cfg)
    return added


def _import_objects(index: FrameIndex, asset: VideoAssets, rows: list[KeyframeRow], cfg) -> int:
    video = index.video(asset.video_id)
    if video is None:
        return 0
    row_start = int(video["row_start"])
    paths = [asset.objects / f"{row.n:03d}.json" for row in rows]
    with ThreadPoolExecutor(_OBJECT_WORKERS) as pool:
        per_frame = list(
            pool.map(
                lambda path: read_objects(path, cfg.aic_object_min_score, cfg.aic_object_top_k),
                paths,
            )
        )
    detections = [
        (row_start + offset, row.frame_idx, labels, ", ".join(labels))
        for offset, (row, labels) in enumerate(zip(rows, per_frame))
        if labels
    ]
    return index.set_objects(asset.video_id, detections) if detections else 0


def start_import(
    root: str | Path | None = None,
    collection: str | None = None,
    with_objects: bool = True,
    force: bool = False,
    limit: int | None = None,
) -> ScanJob:
    """Kick off the import in the background, sharing the scan job registry."""
    cfg = get_config()
    paths = corpus_paths(Path(root) if root else None)
    if not paths["root"].is_dir():
        raise NotADirectoryError(f"Not a folder: {paths['root']}")

    running = indexer.active_job()
    if running is not None:
        raise RuntimeError(
            f"A {running.kind} job is already running ({running.folder}). Wait for it or cancel it."
        )

    job = ScanJob(
        job_id=uuid.uuid4().hex[:12],
        folder=str(paths["root"]),
        collection=collection or cfg.aic_collection,
        kind="aic",
    )
    with indexer._JOBS_LOCK:
        indexer._JOBS[job.job_id] = job

    def worker() -> None:
        with indexer._SCAN_LOCK:
            try:
                import_corpus(
                    root=paths["root"],
                    collection=job.collection,
                    with_objects=with_objects,
                    force=force,
                    limit=limit,
                    job=job,
                )
                if job.status != "cancelled":
                    job.status = "done"
            except Exception as exc:
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.current_video = ""
                job.finished_at = time.time()

    threading.Thread(target=worker, daemon=True, name=f"vision-aic-{job.job_id}").start()
    return job
