"""One function per CLI subcommand.

Every function takes the parsed `argparse.Namespace` for its subcommand and
returns nothing; output goes straight to stdout. Kept deliberately thin: all
of the actual retrieval logic lives in `temporal_video_search`, this module
only calls it and formats the result for a terminal.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

from temporal_video_search import aic, gpu, indexer, kis, rerank, trake, vqa
from temporal_video_search.config import get_config
from temporal_video_search.embedder import get_embedder, loaded_embedders
from temporal_video_search.frames import load_frames, to_thumbnail
from temporal_video_search.store import (
    FrameIndex,
    collection_exists,
    list_collections,
    open_collection,
)


# -- shared helpers --

def _die(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _open(collection: str) -> FrameIndex:
    if not collection_exists(collection):
        _die(f"collection '{collection}' has not been indexed yet. Run 'scan' or 'aic-import' first.")
    return open_collection(collection)


def _print_table(rows: list[list[str]], headers: list[str]) -> None:
    if not rows:
        print("(no rows)")
        return
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _fmt_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def _confirm(question: str) -> bool:
    """Ask a yes/no question. Anything but 'y' means no."""
    if not sys.stdin.isatty():
        print(f"{question} [y/N] (no terminal to ask on; pass --yes to proceed)")
        return False
    try:
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _survey_folder(folder: str, recursive: bool, fps: float | None, force: bool):
    """Walk the folder, printing progress, and return the resulting ScanPlan."""
    def on_progress(done: int, total: int, name: str) -> None:
        pct = round(done / total * 100) if total else 0
        sys.stdout.write(f"\rsurvey: {pct:3d}%  {done}/{total} files  {name[:40]:<40}")
        sys.stdout.flush()

    try:
        plan = indexer.survey_folder(
            folder, recursive=recursive, fps=fps, force=force, on_progress=on_progress
        )
    except NotADirectoryError as exc:
        print()
        _die(str(exc))
    print()
    return plan


def _print_scan_plan(plan) -> None:
    """The estimate a user says yes or no to."""
    print()
    print("scan plan")
    print(f"  folder          : {plan.folder}")
    print(f"  collection      : {plan.collection}")
    print(f"  videos found    : {plan.total_videos}")
    print(f"  to index        : {plan.new_videos}")
    print(f"  already indexed : {plan.skipped_videos} (skipped)")
    if plan.unreadable_videos:
        print(f"  unreadable      : {plan.unreadable_videos}")
    print(f"  new footage     : {_fmt_time(plan.new_duration_s)} ({_fmt_size(plan.new_bytes)})")
    print(f"  sampling        : {plan.fps:g} fps, keeping about {plan.keep_ratio:.0%} after dedup")
    print(f"  frames to embed : about {plan.estimated_frames}")
    print(f"  device          : {plan.device} (about {plan.embed_rate:g} frames/s)")
    print(f"  estimated time  : about {_fmt_time(plan.estimated_seconds)}")
    print(f"  survey took     : {plan.surveyed_s:.1f}s")
    print("  the estimate is a rough guide, not a measurement")
    print()


def _poll_job(job_id: str, label: str) -> dict[str, Any]:
    """Block until a background job finishes, printing a one-line progress bar."""
    while True:
        job = indexer.get_job(job_id)
        if job is None:
            _die(f"job '{job_id}' disappeared")
        payload = job.to_dict()
        pct = round(payload["progress"] * 100)
        bar = ("#" * (pct // 5)).ljust(20)
        sys.stdout.write(
            f"\r{label}: [{bar}] {pct:3d}%  "
            f"{payload['processed_videos']}/{payload['total_videos']} videos  "
            f"{payload['current_video'][:40]:<40}"
        )
        sys.stdout.flush()
        if payload["status"] in ("done", "error", "cancelled"):
            print()
            return payload
        time.sleep(1.0)


# -- status / collections --

def status(args: Any) -> None:
    cfg = get_config()
    embedder = get_embedder()
    running = indexer.active_job()
    payload = {
        "embed_model": cfg.embed_model,
        "embed_loaded": embedder.loaded,
        "embedders_loaded": loaded_embedders(),
        "device": embedder.device,
        "llm_provider": cfg.llm_provider,
        "llm_api_key_set": bool(cfg.llm_api_key),
        "text_model": cfg.text_model,
        "vision_model": cfg.vision_model,
        "fps": cfg.fps,
        "ann": cfg.ann,
        "reranker": rerank.reranker_status(),
        "gpu": gpu.status(),
        "index_root": str(cfg.index_root),
        "collections": len(list_collections()),
        "active_job": running.to_dict() if running else None,
        "aic_root": str(cfg.aic_root),
    }
    if args.json:
        _print_json(payload)
        return
    print(f"embed model      : {payload['embed_model']} (loaded={payload['embed_loaded']}, device={payload['device']})")
    print(f"llm provider     : {payload['llm_provider']} (api key set={payload['llm_api_key_set']})")
    print(f"text / vision    : {payload['text_model']} / {payload['vision_model']}")
    print(f"reranker         : {payload['reranker']}")
    print(f"gpu              : {payload['gpu']}")
    print(f"index root       : {payload['index_root']}")
    print(f"collections      : {payload['collections']}")
    print(f"aic corpus root  : {payload['aic_root']}")
    print(f"active job       : {payload['active_job']}")


def list_collections_cmd(args: Any) -> None:
    rows = list_collections()
    if args.json:
        _print_json(rows)
        return
    table = [
        [
            c["collection"],
            c.get("source", "scan"),
            str(c.get("videos", 0)),
            str(c.get("frames", 0)),
            c.get("ann", ""),
            str(c.get("transcribed", 0)),
            str(c.get("objects", 0)),
        ]
        for c in rows
    ]
    _print_table(table, ["collection", "source", "videos", "frames", "ann", "transcribed", "objects"])


def list_videos(args: Any) -> None:
    index = _open(args.collection)
    try:
        videos = index.videos()
    finally:
        index.close()
    if args.json:
        _print_json(videos)
        return
    table = [
        [v["video_id"], v["name"], _fmt_time(v["duration"]), f"{v['fps']:.1f}", str(v["row_count"])]
        for v in videos
    ]
    _print_table(table, ["video_id", "file_name", "duration", "fps", "frames"])


def optimize(args: Any) -> None:
    index = _open(args.collection)
    try:
        before = index.index_kind
        started = time.time()
        changed = index.convert_to_hnsw(force=args.force)
        result = {
            "collection": args.collection,
            "was": before,
            "ann": index.index_kind,
            "changed": changed,
            "frames": index.n_frames,
            "elapsed_s": round(time.time() - started, 1),
        }
    finally:
        index.close()
    _print_json(result) if args.json else print(result)


def delete_collection(args: Any) -> None:
    import shutil

    cfg = get_config()
    directory = (cfg.index_root / args.collection).resolve()
    if cfg.index_root.resolve() not in directory.parents:
        _die("invalid collection name")
    if not directory.is_dir():
        _die(f"collection '{args.collection}' not found")
    if not args.yes:
        reply = input(f"Delete index for '{args.collection}' at {directory} ? [y/N] ").strip().lower()
        if reply != "y":
            print("cancelled")
            return
    shutil.rmtree(directory)
    print(f"deleted {args.collection}")


def unload_reranker(args: Any) -> None:
    released = rerank.unload_reranker()
    restored = gpu.restore_host(reason="cli rerank-unload") if released else False
    result = {"released": released, "chat_model_restored": restored, "gpu": gpu.status()}
    _print_json(result) if args.json else print(result)


# -- indexing --

def scan(args: Any) -> None:
    recursive = not args.no_recursive

    # Survey first: a scan of a large folder is a long GPU job, so the folder
    # is walked and estimated before anything is loaded, and the user decides
    # whether that cost is worth paying.
    plan = _survey_folder(args.folder, recursive, args.fps, args.force)
    _print_scan_plan(plan)
    if not plan.has_work:
        print("nothing to index: every video in this folder is already up to date")
        print(f"collection: {plan.collection}")
        return
    if not args.yes and not _confirm("Start the scan?"):
        print("cancelled")
        return

    try:
        job = indexer.start_scan(args.folder, recursive=recursive, fps=args.fps, force=args.force)
    except (NotADirectoryError, RuntimeError) as exc:
        _die(str(exc))
    print(f"scanning '{args.folder}' -> collection '{job.collection}' (job {job.job_id})")
    if args.background:
        print(f"running in background. Check with: main.py scan-status {job.job_id}")
        return
    result = _poll_job(job.job_id, "scan")
    if result["status"] == "error":
        _die(result["error"] or "scan failed")
    print(f"done: {result['indexed_frames']} frames from {result['processed_videos']} videos "
          f"({result['skipped_videos']} skipped) in {result['elapsed_s']}s")
    print(f"collection: {job.collection}")


def scan_status(args: Any) -> None:
    job = indexer.get_job(args.job_id)
    if job is None:
        _die("unknown job id")
    payload = job.to_dict()
    if payload["status"] == "done" and collection_exists(job.collection):
        index = open_collection(job.collection)
        try:
            payload["stats"] = index.stats()
        finally:
            index.close()
    _print_json(payload)


def scan_cancel(args: Any) -> None:
    if not indexer.cancel_job(args.job_id):
        _die("no cancellable job with that id")
    print(f"cancelled {args.job_id}")


def transcribe(args: Any) -> None:
    try:
        job = indexer.start_transcription(args.collection, force=args.force)
    except (NotADirectoryError, RuntimeError) as exc:
        _die(str(exc))
    print(f"transcribing '{args.collection}' (job {job.job_id})")
    if args.background:
        print(f"running in background. Check with: main.py scan-status {job.job_id}")
        return
    result = _poll_job(job.job_id, "transcribe")
    if result["status"] == "error":
        _die(result["error"] or "transcription failed")
    print(f"done: {result['indexed_segments']} segments from {result['processed_videos']} videos "
          f"({result['silent_videos']} silent) in {result['elapsed_s']}s")


# -- AIC corpus --

def aic_status(args: Any) -> None:
    root = Path(args.root) if args.root else None
    result = aic.corpus_status(root)
    result["imported"] = collection_exists(result["collection"])
    if result["imported"]:
        index = open_collection(result["collection"])
        try:
            result["stats"] = index.stats()
        finally:
            index.close()
    _print_json(result)


def aic_import(args: Any) -> None:
    try:
        job = aic.start_import(
            root=args.root,
            collection=args.collection,
            with_objects=not args.no_objects,
            force=args.force,
            limit=args.limit,
        )
    except (NotADirectoryError, RuntimeError) as exc:
        _die(str(exc))
    print(f"importing AIC corpus -> collection '{job.collection}' (job {job.job_id})")
    if args.background:
        print(f"running in background. Check with: main.py scan-status {job.job_id}")
        return
    result = _poll_job(job.job_id, "aic-import")
    if result["status"] == "error":
        _die(result["error"] or "import failed")
    print(f"done: {result['indexed_frames']} frames from {result['processed_videos']} videos "
          f"in {result['elapsed_s']}s")


# -- search --

def _print_kis_results(payload: dict[str, Any]) -> None:
    rows = [
        [
            str(r["rank"]),
            r["video_id"],
            r["file_name"],
            str(r["frame_idx"]),
            _fmt_time(r["timestamp"]),
            f"{r['score']:.4f}",
        ]
        for r in payload["results"]
    ]
    _print_table(rows, ["rank", "video_id", "file_name", "frame_idx", "time", "score"])


def _print_vqa_results(payload: dict[str, Any]) -> None:
    for r in payload["results"]:
        print(f"[{r['rank']}] {r['file_name']}  (video_id={r['video_id']}, score={r['score']:.4f})")
        print(f"    frame {r['answer_frame_idx']}  t={_fmt_time(r['answer_timestamp'])}")
        if r["answered"]:
            print(f"    answer     : {r['answer']}")
            print(f"    confidence : {r['confidence']:.2f}")
            print(f"    evidence   : {r['evidence']}")
        elif r.get("error"):
            print(f"    error      : {r['error']}")
        else:
            print("    answer     : not found in the retrieved frames")
        print()


def _print_trake_results(payload: dict[str, Any]) -> None:
    for r in payload["results"]:
        print(f"[{r['rank']}] {r['file_name']}  (video_id={r['video_id']}, score={r['score']:.4f})")
        for event in r["events"]:
            print(f"    {event['id']:<4} frame {event['frame_idx']:<8} "
                  f"t={_fmt_time(event['timestamp']):<8} score={event['score']:.4f}  {event['description']}")
        print()


def _save_result_frames(index: FrameIndex, payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = payload["mode"]
    saved: list[str] = []
    for r in payload.get("results", []):
        video_id = r["video_id"]
        video = index.video(video_id)
        if video is None:
            continue
        if mode == "trake":
            targets = [(e["id"], e["frame_idx"]) for e in r["events"]]
        else:
            targets = [("", r.get("answer_frame_idx", r.get("frame_idx")))]
        indices = [idx for _, idx in targets]
        images = load_frames(index, video_id, video["path"], indices)
        for label, idx in targets:
            image = images.get(idx)
            if image is None:
                continue
            suffix = f"_{label}" if label else ""
            name = f"rank{r['rank']:02d}_{video_id}_frame{idx}{suffix}.jpg"
            path = out_dir / name
            to_thumbnail(image, width=0 or image.width).convert("RGB").save(path, format="JPEG", quality=90)
            saved.append(str(path))
    for path in saved:
        print(f"saved frame: {path}")


def search(args: Any) -> None:
    index = _open(args.collection)
    try:
        if index.n_frames == 0:
            _die("this collection has no indexed frames yet")
        mode = args.mode.lower()
        if mode == "kis":
            payload = kis.kis_search(
                index,
                args.query,
                top_k=args.top_k,
                use_llm=not args.no_llm,
                rerank=not args.no_rerank,
                use_audio=not args.no_audio,
                use_objects=not args.no_objects,
                reranker=args.reranker,
            )
        elif mode == "vqa":
            payload = vqa.vqa_search(
                index,
                args.query,
                top_k=args.top_k,
                use_llm=not args.no_llm,
                use_audio=not args.no_audio,
            )
        elif mode == "trake":
            payload = trake.trake_search(
                index,
                args.query,
                top_k=args.top_k,
                use_llm=not args.no_llm,
                verify=args.verify,
                use_audio=not args.no_audio,
            )
        else:
            _die(f"unknown mode '{args.mode}'. Use kis, vqa or trake.")
            return

        payload["collection"] = args.collection

        if args.json:
            _print_json(payload)
        else:
            if payload.get("error"):
                print(f"error: {payload['error']}")
            print(f"mode={payload['mode']}  query={payload['query']!r}")
            print(f"stats: {payload['stats']}")
            print()
            if mode == "kis":
                _print_kis_results(payload)
            elif mode == "vqa":
                _print_vqa_results(payload)
            else:
                _print_trake_results(payload)

        if args.save_frames:
            _save_result_frames(index, payload, Path(args.save_frames))

        if args.link and payload.get("results"):
            print()
            for r in payload["results"]:
                video = index.video(r["video_id"])
                if video is not None:
                    print(f"[{r['rank']}] {r['file_name']} -> {video['path']}")
    finally:
        index.close()


# -- media --

def frame_cmd(args: Any) -> None:
    index = _open(args.collection)
    try:
        video = index.video(args.video_id)
        if video is None:
            _die(f"video '{args.video_id}' is not in collection '{args.collection}'")
        images = load_frames(index, args.video_id, video["path"], [args.frame_idx])
        image = images.get(args.frame_idx)
        if image is None:
            _die(f"frame {args.frame_idx} could not be decoded")
        if args.width:
            image = to_thumbnail(image, args.width)
        out_path = Path(args.out) if args.out else Path(f"{args.video_id}_frame{args.frame_idx}.jpg")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(out_path, format="JPEG", quality=90)
        print(f"saved: {out_path}")
    finally:
        index.close()


def link_cmd(args: Any) -> None:
    index = _open(args.collection)
    try:
        video = index.video(args.video_id)
        if video is None:
            _die(f"video '{args.video_id}' is not in collection '{args.collection}'")
        path = Path(video["path"])
        result = {
            "video_id": args.video_id,
            "path": str(path),
            "exists": path.is_file(),
            "file_uri": path.resolve().as_uri() if path.is_file() else None,
        }
        if args.frame_idx is not None:
            fps = float(video["fps"]) or 25.0
            result["timestamp"] = round(args.frame_idx / fps, 2)
        _print_json(result) if args.json else print(result["path"])
    finally:
        index.close()
