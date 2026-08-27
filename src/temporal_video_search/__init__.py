"""Temporal Video Search  -  search inside a video collection from the terminal.

Three modes over the same folder-scoped index:
  * KIS    -  Known-Item Search: describe a clip, get video + frame index.
  * VQA    -  Visual Question Answering over a video corpus.
  * TRAKE  -  Temporal Retrieval and Alignment of Key Events.

All three run over the same frame index (SigLIP 2 embeddings in FAISS +
SQLite metadata), built by `temporal_video_search.indexer`.
"""

from temporal_video_search.config import SearchConfig, get_config

__all__ = ["SearchConfig", "get_config"]
