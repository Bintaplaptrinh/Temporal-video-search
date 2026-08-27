# src/temporal_video_search/

The search engine. Everything here is importable and has no dependency on
the CLI - `cli/commands.py` is the only caller outside this package (plus
the optional `api.py`, which is a FastAPI wrapper around the same functions).

| File | Responsibility |
|---|---|
| `config.py` | `SearchConfig` dataclass; every setting is env-overridable (prefix `TVS_`) and `.env` is loaded here via `python-dotenv`. |
| `store.py` | `FrameIndex` - one collection's FAISS vectors + SQLite metadata (videos, frames, transcripts, object detections). |
| `frames.py` | Video discovery, frame sampling (`sample_frames`), single-frame extraction, thumbnailing. |
| `embedder.py` | SigLIP 2 / CLIP text-image embedder, cached per checkpoint (`embedder_for`). |
| `indexer.py` | Folder scanning: walk, sample, embed, write to `FrameIndex`. `survey_folder` estimates a scan (`ScanPlan`) before it runs. Background job registry (`ScanJob`) shared with `aic.py`. |
| `aic.py` | Import the pre-computed AIC-25 corpus (shipped CLIP vectors, keyframes, detections) as a normal collection. |
| `audio.py` | "Add sound source": ffmpeg extraction + PhoWhisper transcription, windowed by segment. |
| `query.py` | Query rewriting: LLM-based paraphrase/step splitting, with a non-LLM fallback. |
| `retrieval.py` | `VideoCandidate`, ANN recall, RRF fusion of the visual/speech/object channels. |
| `temporal.py` | Frame-hit clustering, sliding windows, the ordered dynamic-programming alignment shared by KIS and TRAKE. |
| `kis.py` | Known-Item Search: describe a clip, get back video + frame index. |
| `vqa.py` | Visual Question Answering: retrieval, then a vision-model call over the retrieved frames. |
| `trake.py` | Temporal Retrieval and Alignment of Key Events: one frame index per ordered event. |
| `rerank.py` | Local Qwen3-VL cross-encoder reranker, plus a remote-VLM fallback. |
| `llm.py` | Thin client for the NVIDIA NIM (OpenAI-compatible) chat/vision API, and a local Qwen2-VL alternative. |
| `gpu.py` | VRAM arbitration between this package's models and a host process's chat model (a no-op unless a host registers itself). |
| `api.py` | Optional FastAPI router exposing the same functions over HTTP — not required by the CLI. |

See the diagrams in the top-level `README.md` for how these fit together at
search time.
