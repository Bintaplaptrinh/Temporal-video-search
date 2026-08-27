#!/usr/bin/env python3
"""Temporal Video Search -- terminal entry point.

Usage:
    python main.py <command> [options]

Run `python main.py --help` for the full command list, or
`python main.py <command> --help` for one command's options.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the package importable without installing it: `src/temporal_video_search`.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cli import commands  # noqa: E402  (import after sys.path setup)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="temporal-video-search",
        description="Search inside a video collection from the terminal: KIS, VQA and TRAKE.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, func) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        return p

    # -- status / collections --
    p = add("status", "show model, GPU and index status", commands.status)
    p.add_argument("--json", action="store_true")

    p = add("collections", "list indexed collections", commands.list_collections_cmd)
    p.add_argument("--json", action="store_true")

    p = add("videos", "list videos in one collection", commands.list_videos)
    p.add_argument("--collection", required=True)
    p.add_argument("--json", action="store_true")

    p = add("optimize", "rebuild a collection's vector index as HNSW", commands.optimize)
    p.add_argument("--collection", required=True)
    p.add_argument("--force", action="store_true", help="rebuild even if already HNSW")
    p.add_argument("--json", action="store_true")

    p = add("delete", "delete a collection's index (source videos are untouched)", commands.delete_collection)
    p.add_argument("--collection", required=True)
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    p = add("rerank-unload", "drop the local reranker and free its VRAM", commands.unload_reranker)
    p.add_argument("--json", action="store_true")

    # -- indexing --
    p = add("scan", "scan a folder of videos and build a search index", commands.scan)
    p.add_argument("--folder", required=True, help="path to the folder of videos")
    p.add_argument("--no-recursive", action="store_true", help="do not descend into sub-folders")
    p.add_argument("--fps", type=float, default=None, help="frame sampling rate (default: config)")
    p.add_argument("--force", action="store_true", help="re-index videos even if unchanged")
    p.add_argument("--background", action="store_true", help="return immediately instead of waiting")
    p.add_argument("--yes", action="store_true", help="skip the estimate's confirmation prompt")

    p = add("scan-status", "check progress of a scan / import / transcription job", commands.scan_status)
    p.add_argument("job_id")

    p = add("scan-cancel", "cancel a running job", commands.scan_cancel)
    p.add_argument("job_id")

    p = add("transcribe", "add the speech track of an indexed collection", commands.transcribe)
    p.add_argument("--collection", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--background", action="store_true")

    # -- AIC corpus --
    p = add("aic-status", "show what the AIC corpus offers on disk", commands.aic_status)
    p.add_argument("--root", default=None, help="AIC corpus root (default: config)")

    p = add("aic-import", "import the pre-computed AIC corpus as a collection", commands.aic_import)
    p.add_argument("--root", default=None)
    p.add_argument("--collection", default=None, help="collection name (default: config)")
    p.add_argument("--no-objects", action="store_true", help="skip the object-detection channel")
    p.add_argument("--force", action="store_true", help="rebuild the collection from scratch")
    p.add_argument("--limit", type=int, default=None, help="import only the first N videos")
    p.add_argument("--background", action="store_true")

    # -- search --
    p = add("search", "search a collection: KIS, VQA or TRAKE", commands.search)
    p.add_argument("--collection", required=True)
    p.add_argument("--mode", choices=["kis", "vqa", "trake"], default="kis")
    p.add_argument("--query", required=True, help="for TRAKE: one event per line, e.g. 'E1: ...'")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--no-llm", action="store_true", help="disable LLM query rewriting")
    p.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder rerank (KIS only)")
    p.add_argument("--reranker", choices=["qwen", "vlm", "off"], default=None)
    p.add_argument("--verify", action="store_true", help="verify the top TRAKE result with a vision model")
    p.add_argument("--no-audio", action="store_true", help="disable the speech channel")
    p.add_argument("--no-objects", action="store_true", help="disable the object-detection channel")
    p.add_argument("--json", action="store_true", help="print the raw result payload as JSON")
    p.add_argument("--link", action="store_true", help="print each result's source video path")
    p.add_argument("--save-frames", default=None, metavar="DIR", help="save each result's frame(s) as JPEG into DIR")

    # -- media --
    p = add("frame", "save one frame of a video as a JPEG", commands.frame_cmd)
    p.add_argument("--collection", required=True)
    p.add_argument("--video-id", required=True)
    p.add_argument("--frame-idx", type=int, required=True)
    p.add_argument("--out", default=None, help="output path (default: <video_id>_frame<idx>.jpg)")
    p.add_argument("--width", type=int, default=0, help="resize to this width (0 = original size)")

    p = add("link", "print the source file path of one video", commands.link_cmd)
    p.add_argument("--collection", required=True)
    p.add_argument("--video-id", required=True)
    p.add_argument("--frame-idx", type=int, default=None, help="also compute this frame's timestamp")
    p.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
