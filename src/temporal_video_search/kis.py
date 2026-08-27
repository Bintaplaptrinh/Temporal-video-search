"""KIS  -  Known-Item Search.

The user remembers a specific clip and describes it; the engine returns the
video, its file name and the frame index where the described moment appears.

Pipeline:

    LLM rewrite -> text vectors (one group per query step)
                -> HNSW recall over every frame in the corpus
                -> exact temporal scoring of the shortlisted videos
                   (cluster -> sliding windows -> multi-query -> ordered DP)
                -> RRF fusion with the speech and object channels
                -> cross-encoder rerank of the top candidates

Each stage narrows: approximate over 177k frames, exact over ~60 videos, a
cross-encoder over ~5. Spending the expensive judgement only where the ordering
is still in doubt is what keeps a search interactive.
"""
from __future__ import annotations

import time
from typing import Any

from temporal_video_search.query import expand_query
from temporal_video_search.rerank import rerank_candidates
from temporal_video_search.retrieval import (
    VideoCandidate,
    embed_query_steps,
    fuse_objects,
    fuse_speech,
    search_objects,
    search_speech,
    temporal_rank,
)
from temporal_video_search.store import FrameIndex


def kis_search(
    index: FrameIndex,
    query: str,
    top_k: int = 10,
    use_llm: bool = True,
    rerank: bool = True,
    rerank_top: int = 5,
    use_audio: bool = True,
    use_objects: bool = True,
    reranker: str | None = None,
) -> dict[str, Any]:
    """Run Known-Item Search over one collection."""
    started = time.time()
    expanded = expand_query(query, use_llm=use_llm)
    vectors, owners = embed_query_steps(expanded, index)
    n_steps = max(1, len(expanded.step_texts))
    # Over-fetch before fusion: a video the visual channel ranked 20th can win
    # once speech evidence is folded in.
    candidates, retrieval_stats = temporal_rank(
        index, vectors, owners, n_steps, top_k=max(top_k * 3, 20)
    )

    speech: dict[str, Any] = {}
    if use_audio and index.n_segments > 0:
        speech = search_speech(index, query, keywords=expanded.keywords_vi)
        candidates = fuse_speech(index, candidates, speech, vectors, top_k=top_k)
    else:
        candidates = candidates[:top_k]

    objects: dict[str, Any] = {}
    if use_objects and index.n_objects > 0:
        # Detections confirm what the embedding found  -  run them after speech so
        # both weak channels re-rank the same visually grounded shortlist.
        objects = search_objects(index, query, keywords=expanded.keywords)
        candidates = fuse_objects(candidates, objects, top_k=top_k)

    rerank_info: dict[str, Any] = {"applied": False}
    if rerank and candidates:
        rerank_info = rerank_candidates(
            index,
            expanded.english or query,
            candidates[: max(1, rerank_top)],
            baseline=candidates[0].score,
            backend=reranker,
        )
        candidates.sort(key=lambda c: c.score, reverse=True)

    return {
        "mode": "kis",
        "query": query,
        "expanded": expanded.to_dict(),
        "results": [_result(index, c, rank) for rank, c in enumerate(candidates, start=1)],
        "rerank": rerank_info,
        "stats": {
            "frames_searched": index.n_frames,
            "videos_searched": index.n_videos,
            "ann": index.index_kind,
            **retrieval_stats,
            "ordered": expanded.ordered,
            "segments_searched": index.n_segments,
            "videos_heard": len(speech),
            "audio_used": bool(speech),
            "objects_searched": index.n_objects,
            "videos_with_objects": len(objects),
            "objects_used": bool(objects),
            "elapsed_s": round(time.time() - started, 2),
        },
    }


def _result(index: FrameIndex, candidate: VideoCandidate, rank: int) -> dict[str, Any]:
    payload = candidate.to_dict()
    video = index.video(candidate.video_id) or {}
    payload.update(
        {
            "rank": rank,
            "duration": round(float(video.get("duration") or 0.0), 2),
            "width": int(video.get("width") or 0),
            "height": int(video.get("height") or 0),
        }
    )
    return payload
