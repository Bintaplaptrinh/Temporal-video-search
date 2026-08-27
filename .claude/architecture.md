# Architecture notes

Three layers, and the boundary between them is enforced: `main.py` builds the
argparse tree, `cli/commands.py` formats for a terminal, and everything under
`src/temporal_video_search/` is an importable engine that knows nothing about
the CLI. `api.py` is a second, optional caller of the same engine functions.

## Where things live

- `config.py` - `SearchConfig` singleton via `get_config()`. All defaults.
- `store.py` - `FrameIndex`: FAISS vectors plus a SQLite database holding
  videos, frames, transcripts and object detections, one directory per
  collection under `data/index/`. A collection id is
  `<folder-name-slug>-<sha1 of the resolved path, 12 chars>`.
- `frames.py` - `find_videos`, `probe` (container metadata only, cheap),
  `sample_frames` (grab-skip decode plus a 32x32 grayscale dedup signature),
  `load_frames` (prefers keyframe JPEGs over decoding the mp4).
- `embedder.py` - one wrapper per checkpoint, cached, weights loaded lazily.
  `get_embedder().device` is free to read; touching `.embed_images` loads the
  model.
- `indexer.py` - `survey_folder` (estimate, no models, no decoding),
  `index_folder` (the real work), `transcribe_collection`, and the in-process
  job registry (`ScanJob`, `start_scan`, `get_job`, `cancel_job`).
- `aic.py` - imports the pre-computed AIC-25 corpus, reusing `ScanJob`.
- `retrieval.py` / `temporal.py` - recall, per-video exact rescoring, window
  clustering and the ordered dynamic-programming alignment.
- `kis.py` / `vqa.py` / `trake.py` - the three search modes, each returning a
  payload dict the CLI and the API both print.
- `rerank.py`, `llm.py`, `query.py`, `audio.py`, `gpu.py` - cross-encoder,
  NIM client, query rewriting, speech, VRAM arbitration.

## Invariants worth not breaking

- A result always carries `video_id` plus an absolute `frame_idx`. Timestamps
  are derived (`frame_idx / fps`), never the other way round.
- A collection is queried by the embedder named in its own `embed_model`
  metadata, never by the global default. An imported CLIP corpus and a scanned
  SigLIP corpus live in different vector spaces.
- Indexing is append-only and skips a video whose `mtime` and `size_bytes`
  match what is already stored. `survey_folder` and `index_folder` share that
  exact test; if one changes, change both or the estimate starts lying.
- One scan at a time, guarded by `_SCAN_LOCK`. A second concurrent scan would
  only thrash the GPU.
- Source videos are never copied or modified. Deleting a collection deletes
  an index directory and nothing else.

## The scan estimate

`survey_folder` predicts wall time as
`new_duration / scan_decode_rate + estimated_frames / embed_rate`, where
`estimated_frames` is `min(duration * fps, max_frames_per_video) *
scan_keep_ratio` summed over the videos that are actually new. It is a rough
guide by design: measuring properly would cost as much as the scan itself.
The rates are config knobs, not constants to hard-code around.
