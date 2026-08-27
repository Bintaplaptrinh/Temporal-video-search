"""TRAKE  -  Temporal Retrieval and Alignment of Key Events.

The query is an ordered list of moments (E1, E2, ... En) that happen inside one
video. The answer is one frame index per event, and those frames must appear in
the order the events were given.

Picking each event's best-matching frame independently does not work: events in
a procedure look alike (asparagus entering oil, asparagus leaving oil), so
independent argmax routinely returns frames out of order or all pointing at the
same shot. Instead the whole sequence is aligned at once with dynamic
programming over the video's frame-by-event score matrix, maximising the total
score subject to strictly increasing frame indices  -  the same shape of problem
as monotonic sequence alignment, solved exactly in O(n-k).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from temporal_video_search.embedder import embedder_for
from temporal_video_search.frames import load_frames
from temporal_video_search.llm import extract_json, get_client
from temporal_video_search.query import ExpandedQuery, expand_events, parse_events
from temporal_video_search.retrieval import search_frames, score_video_frames, search_speech
from temporal_video_search.store import FrameIndex
from temporal_video_search.temporal import align_steps, reduce_to_steps

VERIFY_SYSTEM = (
    "You verify whether a sequence of video frames shows a given sequence of "
    "events, in order. You answer with JSON only."
)

VERIFY_PROMPT = """These {n} frames were taken from the video "{file_name}", in chronological order.
They are proposed as the moments of the following events:

{listing}

For each event, judge whether the corresponding frame really shows that moment.

Return a JSON array, one object per event, in order:
- "id": the event label (e.g. "E1")
- "match": 0.0 to 1.0
- "reason": one short sentence

JSON array only."""


def _event_matrix(
    expanded_events: list[ExpandedQuery], index: FrameIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Embed every phrase of every event; return vectors and their event ids."""
    texts: list[str] = []
    owners: list[int] = []
    for position, event in enumerate(expanded_events):
        for text in event.search_texts:
            texts.append(text)
            owners.append(position)
    embedder = embedder_for(index)
    if not texts:
        return np.zeros((0, embedder.dim), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return embedder.embed_texts(texts), np.asarray(owners, dtype=np.int64)


def _reduce_to_events(scores: np.ndarray, owners: np.ndarray, n_events: int) -> np.ndarray:
    """(n_frames, n_variants) -> (n_frames, n_events), max over each event's variants."""
    return reduce_to_steps(scores, owners, n_events)


def align_events(scores: np.ndarray) -> tuple[list[int], float]:
    """Best strictly-increasing frame assignment for the event sequence.

    Thin wrapper over :func:`temporal_video_search.temporal.align_steps`: TRAKE aligns
    events to *frames* while KIS aligns query steps to *windows*, but the
    dynamic program underneath is the same one, and it must stay one
    implementation  -  two copies of an exact algorithm drift.
    """
    return align_steps(scores)


def trake_search(
    index: FrameIndex,
    query: str,
    top_k: int = 5,
    use_llm: bool = True,
    candidate_videos: int = 12,
    verify: bool = False,
    use_audio: bool = True,
) -> dict[str, Any]:
    """Locate an ordered event sequence and align it inside candidate videos."""
    started = time.time()
    events = parse_events(query)
    if not events:
        return {
            "mode": "trake",
            "query": query,
            "events": [],
            "results": [],
            "error": "No events found. Write one event per line, e.g. 'E1: ...'.",
            "stats": {"elapsed_s": round(time.time() - started, 2)},
        }

    expanded_events = expand_events(events, use_llm=use_llm)
    vectors, owners = _event_matrix(expanded_events, index)

    # Shortlist videos: a video is worth aligning only if every event finds some
    # support in it, so shortlist on the weakest event, not the sum.
    frame_scores = search_frames(index, vectors)
    per_video: dict[str, dict[int, float]] = {}
    for hit in frame_scores.values():
        event = int(owners[hit["variant"]]) if owners.size else 0
        bucket = per_video.setdefault(str(hit["video_id"]), {})
        bucket[event] = max(bucket.get(event, -1.0), float(hit["score"]))

    shortlisted = sorted(
        per_video.items(),
        key=lambda item: (len(item[1]), sum(item[1].values())),
        reverse=True,
    )[: max(top_k, candidate_videos)]

    # Speech does not localise individual events well (a 30 s window is coarser
    # than a single moment), but it is a strong signal about *which* video the
    # procedure is in  -  so it is used to widen the shortlist, not to align.
    speech: dict[str, Any] = {}
    if use_audio and index.n_segments > 0:
        speech = search_speech(index, query)
        already = {video_id for video_id, _ in shortlisted}
        for video_id in list(speech)[:candidate_videos]:
            if video_id not in already:
                shortlisted.append((video_id, {}))

    results: list[dict[str, Any]] = []
    for video_id, _ in shortlisted:
        aligned = _align_in_video(index, video_id, vectors, owners, events, expanded_events)
        if aligned is not None:
            results.append(aligned)

    results.sort(key=lambda r: r["score"], reverse=True)
    results = results[:top_k]

    if verify and results:
        _verify(index, results[0], events)

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return {
        "mode": "trake",
        "query": query,
        "events": [
            {
                "id": label,
                "description": description,
                "english": expanded.english,
                "variants": expanded.variants,
            }
            for (label, description), expanded in zip(events, expanded_events)
        ],
        "results": results,
        "stats": {
            "frames_searched": index.n_frames,
            "videos_searched": index.n_videos,
            "videos_aligned": len(shortlisted),
            "segments_searched": index.n_segments,
            "videos_heard": len(speech),
            "audio_used": bool(speech),
            "elapsed_s": round(time.time() - started, 2),
        },
    }


def _align_in_video(
    index: FrameIndex,
    video_id: str,
    vectors: np.ndarray,
    owners: np.ndarray,
    events: list[tuple[str, str]],
    expanded_events: list[ExpandedQuery],
) -> dict[str, Any] | None:
    video = index.video(video_id)
    if video is None:
        return None

    raw_scores, meta = score_video_frames(index, video_id, vectors)
    if raw_scores.shape[0] == 0:
        return None

    scores = _reduce_to_events(raw_scores, owners, len(events))
    positions, total = align_events(scores)
    if not positions:
        return None

    fps = float(video["fps"]) or 25.0
    timeline: list[dict[str, Any]] = []
    for event_position, ((label, description), frame_position) in enumerate(zip(events, positions)):
        frame = meta[frame_position]
        timeline.append(
            {
                "id": label,
                "description": description,
                "english": expanded_events[event_position].english,
                "frame_idx": int(frame["frame_idx"]),
                "timestamp": round(float(frame["timestamp"]), 2),
                "score": round(float(scores[frame_position, event_position]), 4),
            }
        )

    return {
        "video_id": video_id,
        "file_name": video["name"],
        "path": video["path"],
        "rel_path": video["rel_path"],
        "fps": round(fps, 3),
        "duration": round(float(video["duration"] or 0.0), 2),
        "score": round(total / max(len(events), 1), 4),
        "total_score": round(total, 4),
        "frame_idx": timeline[0]["frame_idx"],
        "timestamp": timeline[0]["timestamp"],
        "frame_indices": [event["frame_idx"] for event in timeline],
        "events": timeline,
        "verification": None,
    }


def _verify(index: FrameIndex, result: dict[str, Any], events: list[tuple[str, str]]) -> None:
    """Show the aligned frames to the vision model and record its verdict."""
    indices = [event["frame_idx"] for event in result["events"]]
    decoded = load_frames(index, result["video_id"], result["path"], indices)
    ordered = [(idx, decoded[idx]) for idx in indices if idx in decoded]
    if not ordered:
        result["verification"] = {"applied": False, "error": "no frames could be decoded"}
        return

    decoded_events = [
        (label, description)
        for (label, description), idx in zip(events, indices)
        if idx in decoded
    ]
    listing = "\n".join(
        f"Frame {position} -> {label}: {description}"
        for position, (label, description) in enumerate(decoded_events, start=1)
    )
    try:
        reply = get_client().vision(
            VERIFY_PROMPT.format(n=len(ordered), file_name=result["file_name"], listing=listing),
            [image for _, image in ordered],
            system=VERIFY_SYSTEM,
            max_tokens=120 * len(ordered) + 200,
            temperature=0.1,
            # One frame per event: never thin, or the verdicts stop lining up
            # with the events. Long sequences shrink in resolution instead.
            max_images=len(ordered),
        )
    except Exception as exc:
        result["verification"] = {"applied": False, "error": f"{type(exc).__name__}: {exc}"}
        return

    data = extract_json(reply)
    if not isinstance(data, list):
        result["verification"] = {"applied": False, "error": "verifier did not return JSON"}
        return

    # Verdicts come back positionally against the frames that were actually
    # sent, which is not necessarily every event (a frame can fail to decode),
    # so they are mapped back by label rather than by index.
    by_label = {event["id"]: event for event in result["events"]}
    verdicts: list[dict[str, Any]] = []
    for position, entry in enumerate(data[: len(decoded_events)]):
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("id") or "").strip().upper() or decoded_events[position][0]
        event = by_label.get(label) or by_label.get(decoded_events[position][0])
        if event is None:
            continue
        try:
            match = min(1.0, max(0.0, float(entry.get("match", 0.0))))
        except (TypeError, ValueError):
            match = 0.0
        event["verified"] = round(match, 3)
        verdicts.append(
            {
                "id": event["id"],
                "match": round(match, 3),
                "reason": str(entry.get("reason", ""))[:300],
            }
        )
    result["verification"] = {"applied": bool(verdicts), "verdicts": verdicts}
