"""Per-collection frame index: FAISS vectors + SQLite metadata.

A *collection* is one scanned folder. Frames of a video occupy a contiguous
row range in the FAISS index, recorded on the ``videos`` row as
``row_start``/``row_count``. That layout is what lets TRAKE and VQA pull a
single video's whole frame matrix back out with ``reconstruct_n`` and run exact
in-video maths, which a flat index cannot do with a metadata filter.

Small collections use an exact flat index; large ones use HNSW, which keeps the
same contiguous storage (so ``reconstruct_n`` still works) but walks a
navigable graph instead of every vector. The two-stage pipeline in
:mod:`temporal_video_search.temporal` is built on that split: approximate recall over
the whole corpus, then *exact* rescoring of the few videos it proposed.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np

from temporal_video_search.config import get_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id    TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    name        TEXT NOT NULL,
    rel_path    TEXT NOT NULL,
    fps         REAL NOT NULL,
    frame_count INTEGER NOT NULL,
    duration    REAL NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    size_bytes  INTEGER NOT NULL,
    mtime       REAL NOT NULL,
    row_start   INTEGER NOT NULL,
    row_count   INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    row_id    INTEGER PRIMARY KEY,
    video_id  TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    -- Set only for corpora that ship extracted keyframes (see temporal_video_search.aic):
    -- the image is already a file on disk, so showing or re-reading a frame
    -- never has to seek into the mp4.
    keyframe_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_frames_video ON frames(video_id, frame_idx);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- Speech track. Segments carry their own timestamps so a transcript hit
-- resolves to a frame index exactly like a visual hit does.
CREATE TABLE IF NOT EXISTS transcripts (
    row_id     INTEGER PRIMARY KEY,
    video_id   TEXT NOT NULL,
    start_sec  REAL NOT NULL,
    end_sec    REAL NOT NULL,
    frame_idx  INTEGER NOT NULL,
    text       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transcripts_video ON transcripts(video_id);

-- BM25 over the Vietnamese transcript. Diacritics are preserved: folding them
-- would collide unrelated Vietnamese words (má/mà/mã/mạ).
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
    text,
    video_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 0'
);

-- Per-frame object detections shipped with the corpus. `row_id` is the frame's
-- FAISS row, so an object hit resolves to a vector without a second join.
CREATE TABLE IF NOT EXISTS objects (
    row_id    INTEGER PRIMARY KEY,
    video_id  TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    labels    TEXT NOT NULL,
    summary   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_objects_video ON objects(video_id);

-- BM25 over the detected entity names. English label vocabulary (Open Images),
-- so diacritics folding is harmless here  -  unlike the Vietnamese transcript.
CREATE VIRTUAL TABLE IF NOT EXISTS objects_fts USING fts5(
    summary,
    video_id UNINDEXED,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS audio_index (
    video_id       TEXT PRIMARY KEY,
    segments       INTEGER NOT NULL,
    chars          INTEGER NOT NULL,
    transcribed_at REAL NOT NULL,
    mtime          REAL NOT NULL,
    size_bytes     INTEGER NOT NULL,
    error          TEXT
);
"""


@dataclass
class FrameHit:
    row_id: int
    video_id: int | str
    frame_idx: int
    timestamp: float
    score: float


def collection_id(folder: str | Path) -> str:
    """Stable id for a folder path  -  the on-disk name of its index."""
    resolved = str(Path(folder).expanduser().resolve())
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in Path(resolved).name)[:32]
    return f"{slug or 'root'}-{digest}"


class FrameIndex:
    """Vectors + metadata for one scanned folder."""

    def __init__(self, directory: str | Path, dim: int | None = None, ann: str | None = None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.faiss_path = self.directory / "frames.faiss"
        self.db_path = self.directory / "frames.sqlite"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

        cfg = get_config()
        if self.faiss_path.exists():
            self.index = faiss.read_index(str(self.faiss_path))
            self.dim = self.index.d
        else:
            if dim is None:
                raise ValueError("dim is required when creating a new index")
            self.dim = int(dim)
            # A new index starts flat and is converted once it is big enough:
            # HNSW's graph is built per insertion, so paying for it up front
            # would slow every small collection down for nothing.
            self.index = new_index(self.dim, "flat" if (ann or cfg.ann) == "auto" else (ann or cfg.ann))
        self._tune_search()

    def _migrate(self) -> None:
        """Bring an index built by an older version up to the current schema."""
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(frames)")}
        if "keyframe_path" not in columns:
            self._conn.execute("ALTER TABLE frames ADD COLUMN keyframe_path TEXT")

    def _tune_search(self) -> None:
        """Set the HNSW search beam. Too small a beam silently loses recall."""
        hnsw = getattr(self.index, "hnsw", None)
        if hnsw is not None:
            hnsw.efSearch = max(int(get_config().hnsw_ef_search), 16)

    @property
    def index_kind(self) -> str:
        return "hnsw" if hasattr(self.index, "hnsw") else "flat"

    def convert_to_hnsw(self, force: bool = False) -> bool:
        """Rebuild the vector index as HNSW, keeping every row id.

        Row ids are positions, and the pipeline depends on them lining up with
        ``frames.row_id``, so the vectors are re-added in their existing order
        rather than being re-derived from anything.
        """
        with self._lock:
            if self.index_kind == "hnsw" and not force:
                return False
            total = int(self.index.ntotal)
            graph = new_index(self.dim, "hnsw")
            if total:
                # Reconstructed in blocks: 177k x 512 floats is 350 MB, and a
                # second full copy of it is the peak this avoids.
                for start in range(0, total, 20000):
                    count = min(20000, total - start)
                    graph.add(np.ascontiguousarray(self.index.reconstruct_n(start, count)))
            self.index = graph
            self._tune_search()
            if int(self.index.ntotal) != total:
                raise RuntimeError(
                    f"HNSW rebuild lost rows: {self.index.ntotal} of {total}  -  index left in memory only"
                )
            faiss.write_index(self.index, str(self.faiss_path))
        self.set_meta("ann", "hnsw")
        return True

    def maybe_upgrade_ann(self) -> bool:
        """Convert to HNSW when the collection has outgrown a flat scan."""
        cfg = get_config()
        if cfg.ann == "flat" or self.index_kind == "hnsw":
            return False
        if cfg.ann != "hnsw" and self.n_frames < cfg.ann_min_frames:
            return False
        return self.convert_to_hnsw()

    # -- metadata --

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )
            self._conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    # -- writing --

    def add_video(
        self,
        video_id: str,
        info: dict[str, Any],
        embeddings: np.ndarray,
        frame_indices: list[int],
        timestamps: list[float],
        keyframe_paths: list[str] | None = None,
    ) -> int:
        """Append one video's frames. Returns the number of frames stored."""
        if embeddings.shape[0] == 0:
            return 0
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        with self._lock:
            row_start = self.index.ntotal
            self.index.add(vectors)
            paths = keyframe_paths or [None] * len(frame_indices)
            rows = [
                (row_start + offset, video_id, int(frame_idx), float(ts), path)
                for offset, (frame_idx, ts, path) in enumerate(
                    zip(frame_indices, timestamps, paths)
                )
            ]
            self._conn.executemany(
                "INSERT OR REPLACE INTO frames(row_id, video_id, frame_idx, timestamp, keyframe_path) "
                "VALUES (?,?,?,?,?)",
                rows,
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO videos(video_id, path, name, rel_path, fps, frame_count, "
                "duration, width, height, size_bytes, mtime, row_start, row_count) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    video_id,
                    info["path"],
                    info["name"],
                    info.get("rel_path", info["name"]),
                    float(info.get("fps", 25.0)),
                    int(info.get("frame_count", 0)),
                    float(info.get("duration", 0.0)),
                    int(info.get("width", 0)),
                    int(info.get("height", 0)),
                    int(info.get("size_bytes", 0)),
                    float(info.get("mtime", 0.0)),
                    row_start,
                    len(rows),
                ),
            )
            self._conn.commit()
        return len(rows)

    def save(self) -> None:
        with self._lock:
            faiss.write_index(self.index, str(self.faiss_path))
            self._conn.commit()

    # -- transcripts --

    def set_transcript(
        self,
        video_id: str,
        segments: list[tuple[float, float, int, str]],
        mtime: float,
        size_bytes: int,
        error: str | None = None,
    ) -> int:
        """Replace one video's transcript. Segments are (start, end, frame, text)."""
        with self._lock:
            old = [
                int(r["row_id"])
                for r in self._conn.execute(
                    "SELECT row_id FROM transcripts WHERE video_id = ?", (video_id,)
                )
            ]
            for start in range(0, len(old), 500):
                chunk = old[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                self._conn.execute(
                    f"DELETE FROM transcript_fts WHERE rowid IN ({placeholders})", chunk
                )
            self._conn.execute("DELETE FROM transcripts WHERE video_id = ?", (video_id,))

            chars = 0
            for start_sec, end_sec, frame_idx, text in segments:
                cursor = self._conn.execute(
                    "INSERT INTO transcripts(video_id, start_sec, end_sec, frame_idx, text) "
                    "VALUES (?,?,?,?,?)",
                    (video_id, float(start_sec), float(end_sec), int(frame_idx), text),
                )
                # Same rowid in both tables, so an FTS hit maps straight back.
                self._conn.execute(
                    "INSERT INTO transcript_fts(rowid, text, video_id) VALUES (?,?,?)",
                    (cursor.lastrowid, text, video_id),
                )
                chars += len(text)

            self._conn.execute(
                "INSERT OR REPLACE INTO audio_index"
                "(video_id, segments, chars, transcribed_at, mtime, size_bytes, error) "
                "VALUES (?,?,?,?,?,?,?)",
                (video_id, len(segments), chars, time.time(), float(mtime), int(size_bytes), error),
            )
            self._conn.commit()
        return len(segments)

    def audio_status(self) -> dict[str, dict[str, Any]]:
        return {
            r["video_id"]: dict(r) for r in self._conn.execute("SELECT * FROM audio_index")
        }

    @property
    def n_transcribed(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM audio_index WHERE segments > 0"
        ).fetchone()
        return int(row["c"]) if row else 0

    @property
    def n_segments(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM transcripts").fetchone()
        return int(row["c"]) if row else 0

    def transcript_of(self, video_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._conn.execute(
                "SELECT row_id, start_sec, end_sec, frame_idx, text FROM transcripts "
                "WHERE video_id = ? ORDER BY start_sec",
                (video_id,),
            )
        ]

    def search_transcripts(self, match: str, limit: int = 200) -> list[dict[str, Any]]:
        """BM25 search over transcript segments.

        SQLite returns bm25() as a negative number where more negative is a
        better match; it is flipped here so callers can treat bigger as better
        like every other score in the system.
        """
        if not match.strip() or self.n_segments == 0:
            return []
        try:
            rows = self._conn.execute(
                "SELECT t.row_id, t.video_id, t.start_sec, t.end_sec, t.frame_idx, t.text, "
                "       bm25(transcript_fts) AS rank "
                "FROM transcript_fts f JOIN transcripts t ON t.row_id = f.rowid "
                "WHERE transcript_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # Malformed MATCH expression: treat as no speech evidence rather
            # than failing the whole search.
            return []
        return [{**dict(r), "score": -float(r["rank"])} for r in rows]

    # -- objects --

    def set_objects(self, video_id: str, rows: list[tuple[int, int, list[str], str]]) -> int:
        """Replace one video's detections. Rows are (row_id, frame_idx, labels, summary).

        ``row_id`` is the frame's FAISS row: detections are stored against the
        vector they describe, so an object hit and a visual hit are the same
        kind of address and can be fused without a lookup table.
        """
        with self._lock:
            old = [
                int(r["row_id"])
                for r in self._conn.execute(
                    "SELECT row_id FROM objects WHERE video_id = ?", (video_id,)
                )
            ]
            for start in range(0, len(old), 500):
                chunk = old[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                self._conn.execute(
                    f"DELETE FROM objects_fts WHERE rowid IN ({placeholders})", chunk
                )
            self._conn.execute("DELETE FROM objects WHERE video_id = ?", (video_id,))
            self._conn.executemany(
                "INSERT INTO objects(row_id, video_id, frame_idx, labels, summary) VALUES (?,?,?,?,?)",
                [
                    (int(row_id), video_id, int(frame_idx), json.dumps(labels), summary)
                    for row_id, frame_idx, labels, summary in rows
                ],
            )
            self._conn.executemany(
                "INSERT INTO objects_fts(rowid, summary, video_id) VALUES (?,?,?)",
                [(int(row_id), summary, video_id) for row_id, _, _, summary in rows],
            )
            self._conn.commit()
        return len(rows)

    @property
    def n_objects(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM objects").fetchone()
        return int(row["c"]) if row else 0

    def objects_of(self, row_ids: Iterable[int]) -> dict[int, list[str]]:
        """Detected entity names per frame row, best-scoring first."""
        ids = [int(r) for r in row_ids]
        out: dict[int, list[str]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT row_id, labels FROM objects WHERE row_id IN ({placeholders})", chunk
            ):
                out[int(row["row_id"])] = json.loads(row["labels"])
        return out

    def search_objects(self, match: str, limit: int = 400) -> list[dict[str, Any]]:
        """BM25 over the detection labels, flipped so bigger is better."""
        if not match.strip() or self.n_objects == 0:
            return []
        try:
            rows = self._conn.execute(
                "SELECT o.row_id, o.video_id, o.frame_idx, o.labels, "
                "       bm25(objects_fts) AS rank "
                "FROM objects_fts f JOIN objects o ON o.row_id = f.rowid "
                "WHERE objects_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            {**dict(r), "labels": json.loads(r["labels"]), "score": -float(r["rank"])}
            for r in rows
        ]

    # -- reading --

    @property
    def n_frames(self) -> int:
        return int(self.index.ntotal)

    @property
    def n_videos(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM videos").fetchone()
        return int(row["c"]) if row else 0

    def videos(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM videos ORDER BY rel_path")]

    def video(self, video_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        return dict(row) if row else None

    def keyframe_paths(self, video_id: str, frame_indices: Iterable[int]) -> dict[int, str]:
        """Map absolute frame index -> extracted keyframe file, where one exists."""
        wanted = [int(i) for i in frame_indices]
        if not wanted:
            return {}
        out: dict[int, str] = {}
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT frame_idx, keyframe_path FROM frames "
                f"WHERE video_id = ? AND frame_idx IN ({placeholders}) AND keyframe_path IS NOT NULL",
                [video_id, *chunk],
            ):
                out[int(row["frame_idx"])] = row["keyframe_path"]
        return out

    def nearest_keyframe(self, video_id: str, frame_idx: int) -> str | None:
        """The extracted keyframe closest to ``frame_idx``, if the corpus has any.

        Re-ranking and context windows ask for frames that were never sampled
        (``best +/- 4s``); on a keyframe corpus the honest answer is the nearest
        keyframe rather than nothing.
        """
        row = self._conn.execute(
            "SELECT keyframe_path FROM frames WHERE video_id = ? AND keyframe_path IS NOT NULL "
            "ORDER BY ABS(frame_idx - ?) LIMIT 1",
            (video_id, int(frame_idx)),
        ).fetchone()
        return row["keyframe_path"] if row else None

    def video_ids(self) -> set[str]:
        return {r["video_id"] for r in self._conn.execute("SELECT video_id FROM videos")}

    def rows(self, row_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        ids = [int(r) for r in row_ids]
        if not ids:
            return {}
        out: dict[int, dict[str, Any]] = {}
        # SQLite caps variables per statement; chunk to stay well under it.
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._conn.execute(
                f"SELECT f.row_id, f.video_id, f.frame_idx, f.timestamp, f.keyframe_path, "
                f"       v.name, v.path, v.rel_path, v.fps "
                f"FROM frames f JOIN videos v ON v.video_id = f.video_id "
                f"WHERE f.row_id IN ({placeholders})",
                chunk,
            ):
                out[int(row["row_id"])] = dict(row)
        return out

    def video_frames(self, video_id: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """The video's frame vectors (in temporal order) and their metadata."""
        video = self.video(video_id)
        if not video or video["row_count"] == 0:
            return np.zeros((0, self.dim), dtype=np.float32), []
        start, count = int(video["row_start"]), int(video["row_count"])
        with self._lock:
            vectors = self.index.reconstruct_n(start, count)
        meta = [
            dict(r)
            for r in self._conn.execute(
                "SELECT row_id, frame_idx, timestamp, keyframe_path FROM frames "
                "WHERE video_id = ? ORDER BY row_id",
                (video_id,),
            )
        ]
        return np.ascontiguousarray(vectors, dtype=np.float32), meta

    def search(self, queries: np.ndarray, top_k: int) -> list[list[FrameHit]]:
        """Inner-product search. Both sides are L2-normalised, so score = cosine."""
        if self.index.ntotal == 0:
            return [[] for _ in range(len(queries))]
        q = np.ascontiguousarray(queries, dtype=np.float32)
        k = min(top_k, self.index.ntotal)
        with self._lock:
            hnsw = getattr(self.index, "hnsw", None)
            if hnsw is not None and hnsw.efSearch < k:
                # The beam has to be at least as wide as the result list, or
                # HNSW returns k entries of which only efSearch were considered.
                hnsw.efSearch = int(k)
            scores, indices = self.index.search(q, k)
        flat = [int(i) for row in indices for i in row if i >= 0]
        meta = self.rows(flat)
        results: list[list[FrameHit]] = []
        for score_row, index_row in zip(scores, indices):
            hits: list[FrameHit] = []
            for score, row_id in zip(score_row, index_row):
                info = meta.get(int(row_id))
                if info is None:
                    continue
                hits.append(
                    FrameHit(
                        row_id=int(row_id),
                        video_id=info["video_id"],
                        frame_idx=int(info["frame_idx"]),
                        timestamp=float(info["timestamp"]),
                        score=float(score),
                    )
                )
            results.append(hits)
        return results

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def stats(self) -> dict[str, Any]:
        return {
            "ann": self.index_kind,
            "frames": self.n_frames,
            "videos": self.n_videos,
            "transcribed": self.n_transcribed,
            "segments": self.n_segments,
            "objects": self.n_objects,
            "dim": self.dim,
            "directory": str(self.directory),
        }


def new_index(dim: int, kind: str) -> "faiss.Index":
    """A fresh FAISS index of ``kind``, always inner-product (= cosine here)."""
    cfg = get_config()
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(int(dim), max(4, cfg.hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = max(16, cfg.hnsw_ef_construction)
        index.hnsw.efSearch = max(16, cfg.hnsw_ef_search)
        return index
    return faiss.IndexFlatIP(int(dim))


def open_collection(collection: str, dim: int | None = None) -> FrameIndex:
    return FrameIndex(get_config().index_root / collection, dim=dim)


def collection_exists(collection: str) -> bool:
    return (get_config().index_root / collection / "frames.sqlite").exists()


def list_collections() -> list[dict[str, Any]]:
    """Every folder that has been scanned, newest activity first."""
    root = get_config().index_root
    out: list[dict[str, Any]] = []
    for directory in sorted(root.iterdir()) if root.exists() else []:
        if not (directory / "frames.sqlite").exists():
            continue
        try:
            index = FrameIndex(directory)
        except Exception:
            continue
        try:
            out.append(
                {
                    "collection": directory.name,
                    "folder": index.get_meta("folder", ""),
                    "recursive": index.get_meta("recursive", True),
                    "fps": index.get_meta("fps", 1.0),
                    "indexed_at": index.get_meta("indexed_at", 0.0),
                    "embed_model": index.get_meta("embed_model", ""),
                    "source": index.get_meta("source", "scan"),
                    **index.stats(),
                }
            )
        finally:
            index.close()
    out.sort(key=lambda c: c.get("indexed_at") or 0, reverse=True)
    return out


def frame_hit_dict(hit: FrameHit) -> dict[str, Any]:
    return asdict(hit)
