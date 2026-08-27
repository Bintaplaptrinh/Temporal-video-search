"""Folder scanning: walk a directory tree, sample frames, embed, index.

Scans run on a worker thread and report progress through a small in-process job
registry so the UI can poll ``/api/vision/scan/{job_id}`` while the GPU works.
Re-scanning a folder skips videos whose size and mtime are unchanged, so adding
a few files to a large corpus is cheap.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from temporal_video_search import frames as frame_utils
from temporal_video_search.config import get_config
from temporal_video_search.embedder import get_embedder
from temporal_video_search.store import FrameIndex, collection_id, open_collection


def relative_to_root(root: Path, path: Path) -> str:
    """Path of a video relative to the scanned folder.

    Compared against the *unresolved* path first: a symlinked video inside the
    folder belongs to the collection under its link name, even though resolving
    it would point somewhere else entirely.
    """
    for candidate in (path, path.resolve()):
        try:
            return str(candidate.relative_to(root))
        except ValueError:
            continue
    return path.name


def video_id_for(root: Path, path: Path) -> str:
    """Identity of a video inside a collection: its path relative to the root."""
    return relative_to_root(root, path)


@dataclass
class ScanJob:
    job_id: str
    folder: str
    collection: str
    #: "frames" builds the visual index, "audio" transcribes the speech track
    kind: str = "frames"
    recursive: bool = True
    fps: float = 1.0
    status: str = "pending"  # pending | running | done | error | cancelled
    total_videos: int = 0
    processed_videos: int = 0
    skipped_videos: int = 0
    indexed_frames: int = 0
    indexed_segments: int = 0
    silent_videos: int = 0
    current_video: str = ""
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        elapsed = (self.finished_at or time.time()) - self.started_at
        progress = self.processed_videos / self.total_videos if self.total_videos else 0.0
        return {
            "job_id": self.job_id,
            "folder": self.folder,
            "collection": self.collection,
            "kind": self.kind,
            "recursive": self.recursive,
            "fps": self.fps,
            "status": self.status,
            "total_videos": self.total_videos,
            "processed_videos": self.processed_videos,
            "skipped_videos": self.skipped_videos,
            "indexed_frames": self.indexed_frames,
            "indexed_segments": self.indexed_segments,
            "silent_videos": self.silent_videos,
            "current_video": self.current_video,
            "error": self.error,
            "progress": round(progress, 4),
            "elapsed_s": round(elapsed, 1),
        }


_JOBS: dict[str, ScanJob] = {}
_JOBS_LOCK = threading.Lock()
#: one scan at a time  -  a second concurrent scan would just thrash the GPU
_SCAN_LOCK = threading.Lock()


def get_job(job_id: str) -> ScanJob | None:
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def list_jobs() -> list[dict[str, Any]]:
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    return [j.to_dict() for j in sorted(jobs, key=lambda j: j.started_at, reverse=True)]


def cancel_job(job_id: str) -> bool:
    job = get_job(job_id)
    if job is None or job.status not in {"pending", "running"}:
        return False
    job._cancel.set()
    return True


def active_job() -> ScanJob | None:
    with _JOBS_LOCK:
        for job in _JOBS.values():
            if job.status in {"pending", "running"}:
                return job
    return None


@dataclass
class ScanPlan:
    """What a scan is about to do, worked out before any model is loaded.

    A scan of a large folder is a long, GPU-bound job, and the two things a
    user wants to know before committing to it are how much of the folder is
    actually new and roughly how long it will take. Both can be answered from
    container metadata alone, so the survey walks the folder and probes each
    file  -  no decoding, no embedding  -  and the caller can then ask for
    confirmation.
    """

    folder: str
    collection: str
    recursive: bool
    fps: float
    force: bool
    total_videos: int = 0
    new_videos: int = 0
    skipped_videos: int = 0
    unreadable_videos: int = 0
    new_duration_s: float = 0.0
    total_duration_s: float = 0.0
    new_bytes: int = 0
    estimated_frames: int = 0
    estimated_seconds: float = 0.0
    device: str = "cpu"
    embed_rate: float = 0.0
    decode_rate: float = 0.0
    keep_ratio: float = 0.0
    surveyed_s: float = 0.0

    @property
    def has_work(self) -> bool:
        return self.new_videos > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder": self.folder,
            "collection": self.collection,
            "recursive": self.recursive,
            "fps": self.fps,
            "force": self.force,
            "total_videos": self.total_videos,
            "new_videos": self.new_videos,
            "skipped_videos": self.skipped_videos,
            "unreadable_videos": self.unreadable_videos,
            "new_duration_s": round(self.new_duration_s, 1),
            "total_duration_s": round(self.total_duration_s, 1),
            "new_bytes": self.new_bytes,
            "estimated_frames": self.estimated_frames,
            "estimated_seconds": round(self.estimated_seconds, 1),
            "device": self.device,
            "embed_rate": self.embed_rate,
            "decode_rate": self.decode_rate,
            "keep_ratio": self.keep_ratio,
            "surveyed_s": round(self.surveyed_s, 1),
        }


def survey_folder(
    folder: str | Path,
    recursive: bool = True,
    fps: float | None = None,
    force: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> ScanPlan:
    """Walk ``folder`` and estimate the scan it would take, without running it.

    ``on_progress`` is called as ``(done, total, current_name)`` after every
    file, so a caller can print a progress line while the folder is walked.
    """
    from temporal_video_search.store import collection_exists

    cfg = get_config()
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")
    fps = fps or cfg.fps
    collection = collection_id(root)

    started = time.time()
    videos = frame_utils.find_videos(root, recursive=recursive)

    existing: dict[str, dict[str, Any]] = {}
    if not force and collection_exists(collection):
        index = open_collection(collection)
        try:
            existing = {v["video_id"]: v for v in index.videos()}
        finally:
            index.close()

    plan = ScanPlan(
        folder=str(root),
        collection=collection,
        recursive=recursive,
        fps=fps,
        force=force,
        total_videos=len(videos),
        keep_ratio=cfg.scan_keep_ratio,
        decode_rate=max(cfg.scan_decode_rate, 1e-3),
    )

    device = get_embedder().device
    plan.device = device
    plan.embed_rate = max(
        cfg.scan_embed_rate_gpu if device.startswith("cuda") else cfg.scan_embed_rate_cpu, 1e-3
    )

    if on_progress:
        on_progress(0, plan.total_videos, "")

    for done, path in enumerate(videos, start=1):
        try:
            info = frame_utils.probe(path)
        except Exception:
            plan.unreadable_videos += 1
            if on_progress:
                on_progress(done, plan.total_videos, path.name)
            continue

        plan.total_duration_s += info.duration
        prior = existing.get(video_id_for(root, path))
        unchanged = (
            prior is not None
            and abs(float(prior["mtime"]) - info.mtime) < 1e-6
            and int(prior["size_bytes"]) == info.size_bytes
            and int(prior["row_count"]) > 0
        )
        if unchanged:
            plan.skipped_videos += 1
        else:
            plan.new_videos += 1
            plan.new_duration_s += info.duration
            plan.new_bytes += info.size_bytes
            sampled = min(info.duration * fps, float(cfg.max_frames_per_video))
            plan.estimated_frames += int(round(sampled * cfg.scan_keep_ratio))
        if on_progress:
            on_progress(done, plan.total_videos, path.name)

    plan.estimated_seconds = (
        plan.new_duration_s / plan.decode_rate + plan.estimated_frames / plan.embed_rate
    )
    plan.surveyed_s = time.time() - started
    return plan


def index_folder(
    folder: str | Path,
    recursive: bool = True,
    fps: float | None = None,
    force: bool = False,
    job: ScanJob | None = None,
    on_progress: Callable[[ScanJob], None] | None = None,
) -> dict[str, Any]:
    """Build or refresh the index for ``folder``. Blocking; call from a worker."""
    cfg = get_config()
    root = Path(folder).expanduser().resolve()
    fps = fps or cfg.fps
    collection = collection_id(root)

    videos = frame_utils.find_videos(root, recursive=recursive)
    if job is not None:
        job.total_videos = len(videos)
        job.status = "running"
        if on_progress:
            on_progress(job)

    embedder = get_embedder()
    index: FrameIndex = open_collection(collection, dim=embedder.dim)

    try:
        existing = {v["video_id"]: v for v in index.videos()} if not force else {}
        for path in videos:
            if job is not None and job._cancel.is_set():
                job.status = "cancelled"
                break
            vid = video_id_for(root, path)
            if job is not None:
                job.current_video = path.name
                if on_progress:
                    on_progress(job)
            try:
                info = frame_utils.probe(path)
            except Exception:
                if job is not None:
                    job.processed_videos += 1
                continue

            prior = existing.get(vid)
            unchanged = (
                prior is not None
                and abs(float(prior["mtime"]) - info.mtime) < 1e-6
                and int(prior["size_bytes"]) == info.size_bytes
                and int(prior["row_count"]) > 0
            )
            if unchanged:
                if job is not None:
                    job.skipped_videos += 1
                    job.processed_videos += 1
                    if on_progress:
                        on_progress(job)
                continue

            n = _index_one_video(index, embedder, root, path, info, fps, cfg)
            if job is not None:
                job.indexed_frames += n
                job.processed_videos += 1
                if on_progress:
                    on_progress(job)

        index.set_meta("folder", str(root))
        index.set_meta("recursive", recursive)
        index.set_meta("fps", fps)
        index.set_meta("embed_model", embedder.model_name)
        index.set_meta("indexed_at", time.time())
        index.maybe_upgrade_ann()
        index.set_meta("ann", index.index_kind)
        index.save()
        stats = index.stats()
    finally:
        index.close()

    return {"collection": collection, "folder": str(root), **stats}


def _index_one_video(
    index: FrameIndex,
    embedder,
    root: Path,
    path: Path,
    info: frame_utils.VideoInfo,
    fps: float,
    cfg,
) -> int:
    """Embed one video in batches so RAM stays flat on long files."""
    vid = video_id_for(root, path)
    rel_path = relative_to_root(root, path)

    meta = {
        "path": str(path.resolve()),
        "name": path.name,
        "rel_path": rel_path,
        "fps": info.fps,
        "frame_count": info.frame_count,
        "duration": info.duration,
        "width": info.width,
        "height": info.height,
        "size_bytes": info.size_bytes,
        "mtime": info.mtime,
    }

    batch_images: list = []
    batch_idx: list[int] = []
    batch_ts: list[float] = []
    all_embeddings: list[np.ndarray] = []
    frame_indices: list[int] = []
    timestamps: list[float] = []
    batch_size = max(8, cfg.embed_batch_size)

    def flush() -> None:
        if not batch_images:
            return
        all_embeddings.append(embedder.embed_images(batch_images))
        frame_indices.extend(batch_idx)
        timestamps.extend(batch_ts)
        batch_images.clear()
        batch_idx.clear()
        batch_ts.clear()

    try:
        for sampled in frame_utils.sample_frames(
            path,
            fps=fps,
            dedup_threshold=cfg.dedup_threshold,
            max_frames=cfg.max_frames_per_video,
        ):
            batch_images.append(sampled.image)
            batch_idx.append(sampled.frame_idx)
            batch_ts.append(sampled.timestamp)
            if len(batch_images) >= batch_size:
                flush()
        flush()
    except Exception:
        flush()

    if not all_embeddings:
        return 0
    embeddings = np.concatenate(all_embeddings, axis=0)
    return index.add_video(vid, meta, embeddings, frame_indices, timestamps)


def transcribe_collection(
    collection: str,
    force: bool = False,
    job: ScanJob | None = None,
) -> dict[str, Any]:
    """Transcribe the speech track of every video in an existing collection.

    Runs against the collection rather than the folder so a transcript always
    attaches to a ``video_id`` the visual index already knows  -  the two channels
    have to line up for fusion to mean anything.
    """
    from temporal_video_search import audio as audio_utils

    index = open_collection(collection)
    try:
        videos = index.videos()
        existing = index.audio_status() if not force else {}
        if job is not None:
            job.total_videos = len(videos)
            job.status = "running"

        for video in videos:
            if job is not None and job._cancel.is_set():
                job.status = "cancelled"
                break
            video_id = video["video_id"]
            if job is not None:
                job.current_video = video["name"]

            prior = existing.get(video_id)
            unchanged = (
                prior is not None
                and abs(float(prior["mtime"]) - float(video["mtime"])) < 1e-6
                and int(prior["size_bytes"]) == int(video["size_bytes"])
            )
            if unchanged:
                if job is not None:
                    job.skipped_videos += 1
                    job.processed_videos += 1
                    job.indexed_segments += int(prior["segments"])
                continue

            path = Path(video["path"])
            fps = float(video["fps"]) or 25.0
            try:
                segments = audio_utils.transcribe_video(
                    path, duration=float(video["duration"] or 0.0)
                )
                rows = [
                    # A segment's frame is the middle of the window it was heard
                    # in  -  the safest single frame to show for that speech.
                    (
                        segment.start_sec,
                        segment.end_sec,
                        int(round((segment.start_sec + segment.end_sec) / 2 * fps)),
                        segment.text,
                    )
                    for segment in segments
                ]
                index.set_transcript(
                    video_id, rows, mtime=float(video["mtime"]), size_bytes=int(video["size_bytes"])
                )
                if job is not None:
                    job.indexed_segments += len(rows)
            except audio_utils.AudioUnavailable as exc:
                # A silent video is a normal outcome, not a failure: record it
                # so a re-run does not keep retrying the same file.
                index.set_transcript(
                    video_id, [], mtime=float(video["mtime"]),
                    size_bytes=int(video["size_bytes"]), error=str(exc),
                )
                if job is not None:
                    job.silent_videos += 1
            except Exception as exc:
                index.set_transcript(
                    video_id, [], mtime=0.0, size_bytes=0, error=f"{type(exc).__name__}: {exc}"
                )
                print(f"[warn] transcription failed for {video['name']}: {exc}")

            if job is not None:
                job.processed_videos += 1

        index.set_meta("transcribed_at", time.time())
        index.set_meta("stt_model", "vinai/PhoWhisper-base")
        stats = index.stats()
    finally:
        index.close()
    return {"collection": collection, **stats}


def start_transcription(collection: str, force: bool = False) -> ScanJob:
    """Kick off transcription of a collection in the background."""
    from temporal_video_search.store import collection_exists

    if not collection_exists(collection):
        raise NotADirectoryError(f"Collection '{collection}' has not been indexed yet.")

    running = active_job()
    if running is not None:
        raise RuntimeError(
            f"A {running.kind} job is already running ({running.folder}). Wait for it or cancel it."
        )

    index = open_collection(collection)
    try:
        folder = index.get_meta("folder", collection)
    finally:
        index.close()

    job = ScanJob(
        job_id=uuid.uuid4().hex[:12],
        folder=str(folder),
        collection=collection,
        kind="audio",
    )
    with _JOBS_LOCK:
        _JOBS[job.job_id] = job

    def worker() -> None:
        with _SCAN_LOCK:
            try:
                transcribe_collection(collection, force=force, job=job)
                if job.status != "cancelled":
                    job.status = "done"
            except Exception as exc:
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.current_video = ""
                job.finished_at = time.time()

    threading.Thread(target=worker, daemon=True, name=f"vision-stt-{job.job_id}").start()
    return job


def start_scan(
    folder: str | Path,
    recursive: bool = True,
    fps: float | None = None,
    force: bool = False,
) -> ScanJob:
    """Kick off a background scan and return its job handle immediately."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")

    running = active_job()
    if running is not None:
        raise RuntimeError(f"A scan is already running ({running.folder}). Wait for it or cancel it.")

    cfg = get_config()
    job = ScanJob(
        job_id=uuid.uuid4().hex[:12],
        folder=str(root.resolve()),
        collection=collection_id(root),
        recursive=recursive,
        fps=fps or cfg.fps,
    )
    with _JOBS_LOCK:
        _JOBS[job.job_id] = job

    def worker() -> None:
        with _SCAN_LOCK:
            try:
                index_folder(root, recursive=recursive, fps=fps, force=force, job=job)
                if job.status != "cancelled":
                    job.status = "done"
            except Exception as exc:
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.current_video = ""
                job.finished_at = time.time()

    threading.Thread(target=worker, daemon=True, name=f"vision-scan-{job.job_id}").start()
    return job
