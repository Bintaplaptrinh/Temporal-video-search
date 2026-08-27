# data/

Runtime storage, not source. Nothing under this folder is tracked by git
except this file and `index/.gitkeep`.

- `index/` - one sub-folder per collection, each holding `frames.faiss`
  (vectors) and `frames.sqlite` (video/frame metadata, transcripts, object
  detections). Created automatically by `scan` and `aic-import`. Location is
  configurable with `TVS_INDEX_ROOT`.

Deleting a collection's folder (or running `python main.py delete`) removes
the index only — source videos are never touched or copied.
