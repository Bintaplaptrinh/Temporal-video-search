"""FastAPI routes for Vision Center, mounted by ``app/system/main.py``.

Endpoints:
    GET  /api/vision/status                      feature + model state
    GET  /api/vision/browse?path=...             folder picker
    GET  /api/vision/collections                 scanned folders
    POST /api/vision/scan                        start a folder scan
    GET  /api/vision/scan/{job_id}               scan progress
    POST /api/vision/scan/{job_id}/cancel        stop a scan
    DELETE /api/vision/collections/{collection}  drop an index
    POST /api/vision/collections/{c}/optimize    rebuild the vectors as HNSW
    POST /api/vision/rerank/unload               hand the GPU back to chat
    GET  /api/vision/aic                         AIC corpus status on disk
    POST /api/vision/aic/import                  import the AIC corpus
    POST /api/vision/search                      KIS / VQA / TRAKE
    GET  /api/vision/frame/{collection}/...      frame thumbnail (JPEG)
    GET  /api/vision/video/{collection}/...      video stream (Range aware)
"""
from __future__ import annotations

import io
import mimetypes
import os
import re
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from temporal_video_search import aic, gpu, indexer, kis, rerank, trake, vqa
from temporal_video_search.config import get_config
from temporal_video_search.embedder import get_embedder, loaded_embedders
from temporal_video_search.frames import load_frames, to_thumbnail
from temporal_video_search.store import FrameIndex, collection_exists, list_collections, open_collection

router = APIRouter(prefix="/api/vision", tags=["vision"])

_CHUNK = 1024 * 1024


# -- request models --

class ScanRequest(BaseModel):
    folder: str
    recursive: bool = True
    fps: Optional[float] = None
    force: bool = False


class AicImportRequest(BaseModel):
    """Import the pre-computed AIC corpus. Everything defaults to the config."""

    root: Optional[str] = None
    collection: Optional[str] = None
    with_objects: bool = True
    force: bool = False
    #: import only the first N videos  -  a quick way to smoke-test the corpus
    limit: Optional[int] = None


class TranscribeRequest(BaseModel):
    collection: str
    force: bool = False


class SearchRequest(BaseModel):
    collection: str
    mode: str = "kis"  # kis | vqa | trake
    query: str
    top_k: int = 10
    use_llm: bool = True
    rerank: bool = True
    verify: bool = False
    use_audio: bool = True
    use_objects: bool = True
    #: override the configured reranker for one search: qwen | vlm | off
    reranker: Optional[str] = None


# -- helpers --

def _open(collection: str) -> FrameIndex:
    if not collection_exists(collection):
        raise HTTPException(status_code=404, detail=f"Collection '{collection}' has not been indexed yet.")
    try:
        return open_collection(collection)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cannot open index: {exc}")


def _video_path(index: FrameIndex, video_id: str) -> Path:
    video = index.video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' is not in this collection.")
    path = Path(video["path"])
    if not path.is_file():
        raise HTTPException(status_code=410, detail=f"Video file no longer exists: {path}")
    return path


# -- status & collections --

@router.get("/status")
def vision_status() -> dict[str, Any]:
    cfg = get_config()
    embedder = get_embedder()
    running = indexer.active_job()
    return {
        "available": True,
        "embed_model": cfg.embed_model,
        "embed_loaded": embedder.loaded,
        "embedders_loaded": loaded_embedders(),
        "device": embedder.device,
        "llm_provider": cfg.llm_provider,
        "text_model": cfg.text_model,
        "vision_model": cfg.vision_model,
        "fps": cfg.fps,
        "ann": cfg.ann,
        "window_s": cfg.window_s,
        "reranker": rerank.reranker_status(),
        "gpu": gpu.status(),
        "index_root": str(cfg.index_root),
        "collections": len(list_collections()),
        "active_scan": running.to_dict() if running else None,
        "aic_root": str(cfg.aic_root),
    }


@router.get("/browse")
def browse(path: str = Query(default="")) -> dict[str, Any]:
    """List sub-folders (and a video count) so the UI can pick a folder."""
    from temporal_video_search.config import VIDEO_EXTS

    target = Path(path).expanduser() if path else Path.home()
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Not a folder: {target}")
    target = target.resolve()

    folders: list[dict[str, Any]] = []
    video_count = 0
    try:
        with os.scandir(target) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        folders.append({"name": entry.name, "path": str(target / entry.name)})
                    elif Path(entry.name).suffix.lower() in VIDEO_EXTS:
                        video_count += 1
                except OSError:
                    continue
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied: {target}")

    folders.sort(key=lambda f: f["name"].lower())
    return {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "home": str(Path.home()),
        "folders": folders,
        "video_count": video_count,
    }


@router.get("/collections")
def collections() -> dict[str, Any]:
    return {"collections": list_collections()}


@router.get("/collections/{collection}/videos")
def collection_videos(collection: str) -> dict[str, Any]:
    index = _open(collection)
    try:
        # `stats` is nested rather than spread: it carries its own "videos" key
        # (a count), which would otherwise shadow the video list.
        return {"collection": collection, "videos": index.videos(), "stats": index.stats()}
    finally:
        index.close()


@router.post("/collections/{collection}/optimize")
def optimize_collection(collection: str) -> dict[str, Any]:
    """Rebuild the vector index as HNSW  -  an exact scan does not scale.

    Row ids are preserved, so the SQLite side needs no migration and searches
    keep resolving to the same frames.
    """
    index = _open(collection)
    try:
        before = index.index_kind
        started = time.time()
        changed = index.convert_to_hnsw()
        return {
            "collection": collection,
            "was": before,
            "ann": index.index_kind,
            "changed": changed,
            "frames": index.n_frames,
            "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        index.close()


@router.post("/rerank/unload")
def unload_reranker() -> dict[str, Any]:
    """Drop the local reranker so the chat model can have the GPU back."""
    released = rerank.unload_reranker()
    restored = gpu.restore_host(reason="reranker unloaded") if released else False
    return {"released": released, "chat_model_restored": restored, "gpu": gpu.status()}


@router.delete("/collections/{collection}")
def delete_collection(collection: str) -> dict[str, Any]:
    cfg = get_config()
    directory = (cfg.index_root / collection).resolve()
    if cfg.index_root.resolve() not in directory.parents:
        raise HTTPException(status_code=400, detail="Invalid collection name.")
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="Collection not found.")
    shutil.rmtree(directory)
    return {"deleted": collection}


# -- scanning --

@router.post("/scan")
async def start_scan(request: ScanRequest) -> dict[str, Any]:
    try:
        job = indexer.start_scan(
            request.folder, recursive=request.recursive, fps=request.fps, force=request.force
        )
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return job.to_dict()


@router.post("/transcribe")
def start_transcription(request: TranscribeRequest) -> dict[str, Any]:
    """Add the speech track of an already-indexed folder as a search channel."""
    try:
        job = indexer.start_transcription(request.collection, force=request.force)
    except NotADirectoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return job.to_dict()


@router.get("/collections/{collection}/audio")
def collection_audio(collection: str) -> dict[str, Any]:
    index = _open(collection)
    try:
        status = index.audio_status()
        videos = index.videos()
        return {
            "collection": collection,
            "stt_model": index.get_meta("stt_model", get_config().stt_model),
            "transcribed": index.n_transcribed,
            "segments": index.n_segments,
            "total_videos": len(videos),
            "videos": [
                {
                    "video_id": video["video_id"],
                    "file_name": video["name"],
                    **{
                        key: status.get(video["video_id"], {}).get(key)
                        for key in ("segments", "chars", "transcribed_at", "error")
                    },
                }
                for video in videos
            ],
        }
    finally:
        index.close()


@router.get("/collections/{collection}/transcript")
def collection_transcript(collection: str, video_id: str = Query(...)) -> dict[str, Any]:
    index = _open(collection)
    try:
        return {
            "collection": collection,
            "video_id": video_id,
            "segments": index.transcript_of(urllib.parse.unquote(video_id)),
        }
    finally:
        index.close()


@router.get("/scan/{job_id}")
def scan_status(job_id: str) -> dict[str, Any]:
    job = indexer.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown scan job.")
    payload = job.to_dict()
    if job.status == "done" and collection_exists(job.collection):
        index = open_collection(job.collection)
        try:
            payload["stats"] = index.stats()
        finally:
            index.close()
    return payload


@router.get("/scans")
async def scans() -> dict[str, Any]:
    return {"jobs": indexer.list_jobs()}


@router.post("/scan/{job_id}/cancel")
async def cancel_scan(job_id: str) -> dict[str, Any]:
    if not indexer.cancel_job(job_id):
        raise HTTPException(status_code=404, detail="No cancellable job with that id.")
    return {"cancelled": job_id}


# -- AIC corpus --

@router.get("/aic")
def aic_status(root: str = Query(default="")) -> dict[str, Any]:
    """What the AIC corpus offers on disk, and whether it is imported yet."""
    status = aic.corpus_status(Path(root) if root else None)
    status["imported"] = collection_exists(status["collection"])
    if status["imported"]:
        index = open_collection(status["collection"])
        try:
            status["stats"] = index.stats()
        finally:
            index.close()
    return status


@router.post("/aic/import")
def aic_import(request: AicImportRequest) -> dict[str, Any]:
    """Build a searchable collection from the shipped features + detections."""
    try:
        job = aic.start_import(
            root=request.root or None,
            collection=request.collection or None,
            with_objects=request.with_objects,
            force=request.force,
            limit=request.limit,
        )
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return job.to_dict()


# -- search --

@router.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    index = _open(request.collection)
    try:
        if index.n_frames == 0:
            raise HTTPException(status_code=409, detail="This collection has no indexed frames yet.")
        mode = (request.mode or "kis").lower()
        if mode == "kis":
            payload = kis.kis_search(
                index,
                query,
                top_k=request.top_k,
                use_llm=request.use_llm,
                rerank=request.rerank,
                use_audio=request.use_audio,
                use_objects=request.use_objects,
                reranker=request.reranker,
            )
        elif mode == "vqa":
            payload = vqa.vqa_search(
                index,
                query,
                top_k=request.top_k,
                use_llm=request.use_llm,
                use_audio=request.use_audio,
            )
        elif mode == "trake":
            payload = trake.trake_search(
                index,
                query,
                top_k=request.top_k,
                use_llm=request.use_llm,
                verify=request.verify,
                use_audio=request.use_audio,
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unknown mode '{request.mode}'. Use kis, vqa or trake.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    finally:
        index.close()

    payload["collection"] = request.collection
    return payload


# -- media --

@router.get("/frame/{collection}")
def frame_image(
    collection: str,
    video_id: str = Query(...),
    frame_idx: int = Query(0),
    width: int = Query(0),
) -> Response:
    """One frame as JPEG  -  the thumbnail behind every result card.

    An imported keyframe corpus answers this from the extracted JPEG, so a
    result grid costs no video decoding at all.
    """
    index = _open(collection)
    try:
        vid = urllib.parse.unquote(video_id)
        video = index.video(vid)
        if video is None:
            raise HTTPException(status_code=404, detail=f"Video '{vid}' is not in this collection.")
        image = load_frames(index, vid, video["path"], [frame_idx]).get(frame_idx)
    finally:
        index.close()

    if image is None:
        raise HTTPException(status_code=404, detail="Frame could not be decoded.")
    image = to_thumbnail(image, width or get_config().thumbnail_width)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/video/{collection}")
def video_stream(request: Request, collection: str, video_id: str = Query(...)) -> Response:
    """Serve the source file, honouring Range so the player can seek."""
    index = _open(collection)
    try:
        path = _video_path(index, urllib.parse.unquote(video_id))
    finally:
        index.close()

    media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    file_size = path.stat().st_size
    range_header = request.headers.get("range") or request.headers.get("Range")
    if not range_header:
        return FileResponse(
            str(path),
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="Malformed Range header.")
    start = int(match.group(1)) if match.group(1) else 0
    end = int(match.group(2)) if match.group(2) else min(file_size - 1, start + _CHUNK * 4 - 1)
    start = max(0, min(start, file_size - 1))
    end = max(start, min(end, file_size - 1))
    length = end - start + 1

    def stream():
        with open(path, "rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(_CHUNK, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(
        stream(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        },
    )
