"""Shared retrieval mechanics for all three Search modes.

Scoring in one place so KIS, VQA and TRAKE rank identically:

* A frame's score is the **max** similarity over the query's phrase variants  - 
  one good caption match should win, and averaging would let three mediocre
  paraphrases drown it out.
* A video is scored on its best *moment*, not its best frame: ANN recall picks
  the videos, then :mod:`temporal_video_search.temporal` rescores each one exactly,
  slides a window over its keyframes and  -  for a query that describes several
  moments  -  requires them to appear in the order the user wrote them.

:func:`rank_videos` keeps the older frame-pooling behaviour for callers that
want it (and as the fallback when temporal ranking is switched off).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from temporal_video_search import audio
from temporal_video_search.config import get_config
from temporal_video_search.embedder import embedder_for, get_embedder
from temporal_video_search.query import ExpandedQuery
from temporal_video_search.store import FrameIndex
from temporal_video_search.temporal import TemporalMatch, match_video, shortlist_videos


@dataclass
class VideoCandidate:
    video_id: str
    name: str
    path: str
    rel_path: str
    fps: float
    score: float
    best_frame_idx: int
    best_timestamp: float
    frames: list[dict[str, Any]] = field(default_factory=list)
    #: kept separate from `score` so the UI can show which channel found this
    visual_score: float = 0.0
    audio_score: float = 0.0
    #: how much of the query the best transcript hit actually covers, 0.0-1.0
    audio_confidence: float = 0.0
    speech: list[dict[str, Any]] = field(default_factory=list)
    #: object-detection channel (corpora that ship detections, e.g. AIC)
    object_score: float = 0.0
    object_confidence: float = 0.0
    objects: list[str] = field(default_factory=list)
    #: the matched moment: {start, end, duration} in seconds
    segment: dict[str, Any] | None = None
    #: one entry per query step, in order, for a multi-step query
    timeline: list[dict[str, Any]] = field(default_factory=list)
    #: how much the ordering constraint cost this video (0 = already in order)
    disorder: float = 0.0
    #: the cross-encoder's 0..1 verdict, when a reranker ran
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "file_name": self.name,
            "path": self.path,
            "rel_path": self.rel_path,
            "fps": round(self.fps, 3),
            "score": round(self.score, 4),
            "visual_score": round(self.visual_score, 4),
            "audio_score": round(self.audio_score, 4),
            "audio_confidence": round(self.audio_confidence, 3),
            "frame_idx": self.best_frame_idx,
            "timestamp": round(self.best_timestamp, 2),
            "frames": self.frames,
            "speech": self.speech,
            "object_score": round(self.object_score, 4),
            "object_confidence": round(self.object_confidence, 3),
            "objects": self.objects,
            "segment": self.segment,
            "timeline": self.timeline,
            "disorder": round(self.disorder, 4),
            "rerank_score": round(self.rerank_score, 3) if self.rerank_score is not None else None,
        }


def embed_query(expanded: ExpandedQuery, index: FrameIndex | None = None) -> np.ndarray:
    """Embed every phrase variant of a query into one (n, dim) matrix.

    The embedder comes from the collection when one is given: an imported CLIP
    corpus and a scanned SigLIP folder are different spaces, and only the tower
    that produced a collection's vectors can query it.
    """
    embedder = embedder_for(index) if index is not None else get_embedder()
    return embedder.embed_texts(expanded.search_texts)


def embed_query_steps(
    expanded: ExpandedQuery, index: FrameIndex | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Embed the query grouped by step; returns vectors and their step ids.

    A plain query is one step with every paraphrase as a variant, so callers do
    not need two code paths  -  the ordered case only adds more groups.
    """
    embedder = embedder_for(index) if index is not None else get_embedder()
    texts: list[str] = []
    owners: list[int] = []
    for step, group in enumerate(expanded.step_texts):
        for text in group:
            cleaned = " ".join((text or "").split())
            # Filtered here rather than inside the embedder, which drops blanks
            # silently and would leave `owners` pointing at the wrong rows.
            if cleaned:
                texts.append(cleaned)
                owners.append(step)
    if not texts:
        return np.zeros((0, embedder.dim), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return embedder.embed_texts(texts), np.asarray(owners, dtype=np.int64)


def search_frames(index: FrameIndex, vectors: np.ndarray, recall: int | None = None) -> dict[int, dict[str, Any]]:
    """Search with each variant and keep, per frame row, its best-scoring hit."""
    cfg = get_config()
    recall = recall or cfg.recall_frames
    if vectors.shape[0] == 0 or index.n_frames == 0:
        return {}
    best: dict[int, dict[str, Any]] = {}
    for variant_position, hits in enumerate(index.search(vectors, recall)):
        for hit in hits:
            current = best.get(hit.row_id)
            if current is None or hit.score > current["score"]:
                best[hit.row_id] = {
                    "row_id": hit.row_id,
                    "video_id": hit.video_id,
                    "frame_idx": hit.frame_idx,
                    "timestamp": hit.timestamp,
                    "score": hit.score,
                    "variant": variant_position,
                }
    return best


def rank_videos(
    index: FrameIndex,
    frame_scores: dict[int, dict[str, Any]],
    top_k: int = 10,
    frames_per_video: int = 6,
) -> list[VideoCandidate]:
    """Group frame hits by video and rank: best frame + supporting-frame bonus."""
    cfg = get_config()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for hit in frame_scores.values():
        grouped.setdefault(str(hit["video_id"]), []).append(hit)

    candidates: list[VideoCandidate] = []
    for video_id, hits in grouped.items():
        video = index.video(video_id)
        if video is None:
            continue
        hits.sort(key=lambda h: h["score"], reverse=True)
        best = hits[0]
        support = hits[1 : 1 + cfg.support_frames]
        support_score = float(np.mean([h["score"] for h in support])) if support else 0.0
        score = best["score"] + cfg.support_weight * support_score * (len(support) / max(cfg.support_frames, 1))

        candidates.append(
            VideoCandidate(
                video_id=video_id,
                name=video["name"],
                path=video["path"],
                rel_path=video["rel_path"],
                fps=float(video["fps"]),
                score=score,
                visual_score=score,
                best_frame_idx=int(best["frame_idx"]),
                best_timestamp=float(best["timestamp"]),
                frames=[
                    {
                        "frame_idx": int(h["frame_idx"]),
                        "timestamp": round(float(h["timestamp"]), 2),
                        "score": round(float(h["score"]), 4),
                    }
                    for h in hits[:frames_per_video]
                ],
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_k]


def temporal_rank(
    index: FrameIndex,
    vectors: np.ndarray,
    owners: np.ndarray,
    n_steps: int,
    top_k: int = 10,
    frames_per_video: int = 6,
    recall: int | None = None,
) -> tuple[list[VideoCandidate], dict[str, Any]]:
    """The full pipeline: ANN recall -> exact temporal scoring -> ranked videos.

    Returns the candidates and a small stats dict, so the UI can show how much
    of the corpus the approximate stage actually looked at.
    """
    cfg = get_config()
    frame_scores = search_frames(index, vectors, recall)
    shortlist = shortlist_videos(frame_scores, cfg.temporal_candidates)

    candidates: list[VideoCandidate] = []
    for video_id in shortlist:
        video = index.video(video_id)
        if video is None:
            continue
        match = match_video(index, video_id, vectors, owners, n_steps)
        if match is None:
            continue
        candidates.append(_candidate_from(video, match, frames_per_video))

    candidates.sort(key=lambda c: c.score, reverse=True)
    stats = {
        "frames_matched": len(frame_scores),
        "videos_shortlisted": len(shortlist),
        "videos_scored": len(candidates),
        "steps": n_steps,
    }
    return candidates[:top_k], stats


def _candidate_from(
    video: dict[str, Any], match: TemporalMatch, frames_per_video: int
) -> VideoCandidate:
    """Turn one video's temporal match into the candidate the API returns."""
    meta = match.meta
    timeline = match.timeline
    start_time, end_time = match.span()

    # Every step's own frame comes first, so a multi-step result always shows
    # the whole sequence even when one step scored much lower than the others.
    picked: list[tuple[int, float]] = [
        (position, timeline.step_scores[step]) for step, position in enumerate(timeline.peaks)
    ]
    seen = {position for position, _ in picked}
    for window_position in dict.fromkeys(timeline.windows):
        window = match.windows[window_position]
        for position in range(window.start, window.end):
            if position not in seen:
                seen.add(position)
                picked.append((position, float(window.scores.max())))
    ranked = sorted(picked, key=lambda item: item[1], reverse=True)[:frames_per_video]

    best_position = timeline.peaks[0]
    return VideoCandidate(
        video_id=str(video["video_id"]),
        name=video["name"],
        path=video["path"],
        rel_path=video["rel_path"],
        fps=float(video["fps"]) or 25.0,
        score=match.score,
        visual_score=match.score,
        best_frame_idx=int(meta[best_position]["frame_idx"]),
        best_timestamp=float(meta[best_position]["timestamp"]),
        frames=[
            {
                "frame_idx": int(meta[position]["frame_idx"]),
                "timestamp": round(float(meta[position]["timestamp"]), 2),
                "score": round(float(score), 4),
            }
            for position, score in ranked
        ],
        segment={
            "start": round(float(start_time), 2),
            "end": round(float(end_time), 2),
            "duration": round(float(max(0.0, end_time - start_time)), 2),
        },
        timeline=[
            {
                "step": step + 1,
                "frame_idx": int(meta[position]["frame_idx"]),
                "timestamp": round(float(meta[position]["timestamp"]), 2),
                "score": round(float(timeline.step_scores[step]), 4),
            }
            for step, position in enumerate(timeline.peaks)
        ]
        if len(timeline.peaks) > 1
        else [],
        disorder=float(timeline.disorder),
    )


# -- object channel --

#: Detection labels come from a fixed, coarse vocabulary (Open Images), so a
#: single matching word means much less than a matching narration phrase. These
#: bounds are correspondingly stricter about what counts as evidence.
OBJECT_COVERAGE_FLOOR = 0.25
OBJECT_COVERAGE_CEILING = 0.75


def object_confidence(covered: int, coverage: float) -> float:
    """0.0 = one incidental label matched, 1.0 = the frame holds the query's things."""
    if covered < 1:
        return 0.0
    span = OBJECT_COVERAGE_CEILING - OBJECT_COVERAGE_FLOOR
    return max(0.0, min(1.0, (coverage - OBJECT_COVERAGE_FLOOR) / span))


def search_objects(
    index: FrameIndex,
    query: str,
    keywords: Iterable[str] = (),
    limit: int = 600,
) -> dict[str, list[dict[str, Any]]]:
    """BM25 over per-frame detection labels, grouped per video.

    Only the English side of the query is used: the labels are English, and the
    raw Vietnamese query would contribute nothing but noise terms.
    """
    if index.n_objects == 0:
        return {}
    terms = audio.query_terms(" ".join(str(k) for k in keywords) or query)
    if not terms:
        return {}
    hits = index.search_objects(audio.fts_match_expression(terms), limit=limit)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for hit in hits:
        covered, coverage = audio.term_coverage(", ".join(hit["labels"]), terms)
        hit["coverage"] = round(coverage, 3)
        hit["confidence"] = round(object_confidence(covered, coverage), 3)
        if hit["confidence"] <= 0.0:
            continue
        grouped.setdefault(str(hit["video_id"]), []).append(hit)
    for frames in grouped.values():
        frames.sort(key=lambda h: (h["confidence"], h["score"]), reverse=True)
    return grouped


def fuse_objects(
    candidates: list[VideoCandidate],
    objects: dict[str, list[dict[str, Any]]],
    top_k: int,
    weight: float | None = None,
) -> list[VideoCandidate]:
    """Re-rank candidates with the object channel, by RRF like speech.

    Unlike speech, an object-only video is never promoted: "there is a lantern
    somewhere in this video" is true of thousands of frames and would flood the
    result list. Detections confirm or demote what vision already proposed.
    """
    cfg = get_config()
    weight = cfg.object_weight if weight is None else weight
    if not objects or not candidates:
        return candidates[:top_k]

    visual_rank = {c.video_id: rank for rank, c in enumerate(candidates, start=1)}
    seen = [
        (video_id, hits)
        for video_id, hits in objects.items()
        if video_id in visual_rank
    ]
    seen.sort(key=lambda item: (item[1][0]["confidence"], item[1][0]["score"]), reverse=True)
    object_rank = {video_id: rank for rank, (video_id, _) in enumerate(seen, start=1)}

    by_id = {c.video_id: c for c in candidates}
    for video_id, hits in seen:
        candidate = by_id[video_id]
        candidate.object_score = float(hits[0]["score"])
        candidate.object_confidence = float(hits[0]["confidence"])
        candidate.objects = list(hits[0]["labels"])

    for candidate in candidates:
        base = 1.0 / (RRF_K + visual_rank[candidate.video_id])
        found = (
            1.0 / (RRF_K + object_rank[candidate.video_id])
            if candidate.video_id in object_rank
            else 0.0
        )
        candidate.score = base + weight * candidate.object_confidence * found

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_k]


#: RRF damping. 60 is the value from the original Cormack et al. paper and is
#: what keeps one channel's runaway top hit from dominating the other's.
RRF_K = 60


def search_speech(index: FrameIndex, query: str, keywords: Iterable[str] = (), limit: int = 300) -> dict[str, list[dict[str, Any]]]:
    """BM25 over the transcript, grouped per video, best segment first.

    Each hit carries a ``confidence``: BM25 returns a top result for *any*
    query with content words, so a query that describes only what is visible
    still gets speech "evidence" that is really just common-word overlap.
    Confidence measures how much of the query the segment actually contains,
    and fusion scales by it  -  noise ends up weighted at zero.
    """
    terms = audio.query_terms(query, extra=keywords)
    if not terms:
        return {}
    hits = index.search_transcripts(audio.fts_match_expression(terms), limit=limit)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for hit in hits:
        covered, coverage = audio.term_coverage(hit["text"], terms)
        hit["covered_terms"] = covered
        hit["coverage"] = round(coverage, 3)
        hit["confidence"] = round(audio.speech_confidence(covered, coverage), 3)
        grouped.setdefault(str(hit["video_id"]), []).append(hit)
    for segments in grouped.values():
        segments.sort(key=lambda s: (s["confidence"], s["score"]), reverse=True)
    # A video whose best segment is indistinguishable from noise contributes
    # nothing, and must not be allowed to occupy a fused rank.
    return {
        video_id: segments
        for video_id, segments in grouped.items()
        if segments and segments[0]["confidence"] > 0.0
    }


def fuse_speech(
    index: FrameIndex,
    candidates: list[VideoCandidate],
    speech: dict[str, list[dict[str, Any]]],
    vectors: np.ndarray,
    top_k: int,
    audio_weight: float | None = None,
    frames_per_video: int = 6,
) -> list[VideoCandidate]:
    """Blend visual and speech rankings with Reciprocal Rank Fusion.

    RRF rather than a weighted sum of the raw scores: SigLIP cosines sit around
    0.05-0.20 while BM25 is unbounded and negative, so the two are not on any
    common scale and normalising them per-query is unstable. RRF only needs the
    two orderings, which is exactly what both channels are trustworthy about.

    A video found *only* by speech is a legitimate result  -  narration often
    describes what no frame shows  -  so speech-only videos are promoted into the
    candidate set rather than being restricted to re-ranking what vision found.
    """
    cfg = get_config()
    weight = cfg.audio_weight if audio_weight is None else audio_weight
    if not speech:
        return candidates[:top_k]

    by_id = {candidate.video_id: candidate for candidate in candidates}
    visual_rank = {candidate.video_id: rank for rank, candidate in enumerate(candidates, start=1)}

    audio_order = sorted(speech.items(), key=lambda item: item[1][0]["score"], reverse=True)
    audio_rank = {video_id: rank for rank, (video_id, _) in enumerate(audio_order, start=1)}

    for video_id, segments in audio_order:
        candidate = by_id.get(video_id)
        if candidate is None:
            # Speech-only promotion: legitimate when narration describes what no
            # frame shows, but a weak transcript match must not invent a result
            # the visual channel never found.
            if segments[0]["confidence"] < 0.5:
                continue
            video = index.video(video_id)
            if video is None:
                continue
            candidate = VideoCandidate(
                video_id=video_id,
                name=video["name"],
                path=video["path"],
                rel_path=video["rel_path"],
                fps=float(video["fps"]) or 25.0,
                score=0.0,
                best_frame_idx=int(segments[0]["frame_idx"]),
                best_timestamp=float(segments[0]["start_sec"]),
            )
            by_id[video_id] = candidate
        candidate.audio_score = float(segments[0]["score"])
        candidate.audio_confidence = float(segments[0]["confidence"])
        candidate.speech = [
            {
                "start_sec": round(float(s["start_sec"]), 2),
                "end_sec": round(float(s["end_sec"]), 2),
                "frame_idx": int(s["frame_idx"]),
                "text": s["text"],
                "score": round(float(s["score"]), 3),
                "coverage": s["coverage"],
                "confidence": s["confidence"],
            }
            for s in segments[:3]
        ]

    fused: list[VideoCandidate] = []
    for video_id, candidate in by_id.items():
        visual = 1.0 / (RRF_K + visual_rank[video_id]) if video_id in visual_rank else 0.0
        heard = 1.0 / (RRF_K + audio_rank[video_id]) if video_id in audio_rank else 0.0
        # Scale the speech channel by how much of the query it really covers, so
        # a confident transcript match can outrank vision while a marginal one
        # only nudges the order.
        candidate.score = visual + weight * candidate.audio_confidence * heard
        fused.append(candidate)

    fused.sort(key=lambda c: c.score, reverse=True)
    fused = fused[:top_k]

    # Speech localises *when*, vision localises *what*: for a video whose speech
    # matched, re-pick the frame as the best-looking frame inside the spoken
    # window, which beats both channels' own guess.
    for candidate in fused:
        if candidate.speech and candidate.audio_confidence >= 0.5:
            _refocus_on_speech(index, candidate, vectors, frames_per_video)
    return fused


def _refocus_on_speech(
    index: FrameIndex,
    candidate: VideoCandidate,
    vectors: np.ndarray,
    frames_per_video: int,
) -> None:
    window = candidate.speech[0]
    scores, meta = score_video_frames(index, candidate.video_id, vectors)
    if scores.shape[0] == 0 or not meta:
        candidate.best_frame_idx = int(window["frame_idx"])
        candidate.best_timestamp = float(window["start_sec"])
        return

    per_frame = scores.max(axis=1)
    inside = [
        position
        for position, frame in enumerate(meta)
        if window["start_sec"] <= float(frame["timestamp"]) <= window["end_sec"]
    ]
    if not inside:
        # Speech window falls between sampled frames: take the nearest one.
        target = (window["start_sec"] + window["end_sec"]) / 2
        inside = [min(range(len(meta)), key=lambda i: abs(float(meta[i]["timestamp"]) - target))]

    best = max(inside, key=lambda position: float(per_frame[position]))
    candidate.best_frame_idx = int(meta[best]["frame_idx"])
    candidate.best_timestamp = float(meta[best]["timestamp"])

    ranked = sorted(inside, key=lambda position: float(per_frame[position]), reverse=True)
    spoken = [
        {
            "frame_idx": int(meta[position]["frame_idx"]),
            "timestamp": round(float(meta[position]["timestamp"]), 2),
            "score": round(float(per_frame[position]), 4),
        }
        for position in ranked[:frames_per_video]
    ]
    existing = {frame["frame_idx"] for frame in spoken}
    candidate.frames = spoken + [f for f in candidate.frames if f["frame_idx"] not in existing][
        : max(0, frames_per_video - len(spoken))
    ]


def score_video_frames(index: FrameIndex, video_id: str, vectors: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Exact similarity of every indexed frame of one video against ``vectors``.

    Returns ``(scores, meta)`` where ``scores`` has shape (n_frames, n_vectors)
    and ``meta`` carries the frame index and timestamp of each row, in temporal
    order. This is the primitive TRAKE aligns over and VQA re-ranks with.
    """
    frame_vectors, meta = index.video_frames(video_id)
    if frame_vectors.shape[0] == 0 or vectors.shape[0] == 0:
        return np.zeros((frame_vectors.shape[0], vectors.shape[0]), dtype=np.float32), meta
    return frame_vectors @ np.ascontiguousarray(vectors, dtype=np.float32).T, meta


def context_frames(
    candidate: VideoCandidate,
    n: int = 8,
    window_frames: int | None = None,
) -> list[int]:
    """Frame indices to show a vision model: the best frames plus their context.

    Retrieved frames alone can be ambiguous (a recipe card may be legible one
    second later), so the window around the best hit is sampled too.
    """
    picked = [f["frame_idx"] for f in candidate.frames[: max(1, n // 2)]]
    span = window_frames if window_frames is not None else int(max(candidate.fps, 1.0) * 4)
    best = candidate.best_frame_idx
    for offset in (-2, -1, 1, 2):
        picked.append(max(0, best + offset * span))
    unique = sorted(set(int(i) for i in picked))
    if len(unique) <= n:
        return unique
    # Keep the best frame and thin the rest evenly across the span.
    step = len(unique) / n
    thinned = {unique[min(len(unique) - 1, int(i * step))] for i in range(n)}
    thinned.add(best)
    return sorted(thinned)
