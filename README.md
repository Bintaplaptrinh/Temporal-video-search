# Temporal Video Search

A terminal tool for searching inside a video collection. Point it at a
folder of videos (or import the pre-computed AIC-25 corpus), then ask it
questions from the command line and get back a video, a frame index, and a
JPEG or file link you can check the answer against.

Three search modes over the same folder-scoped index:

| Mode | Question it answers | Output |
|---|---|---|
| **KIS** - Known-Item Search | "Which video is the clip I'm remembering?" | video, file name, frame index |
| **VQA** - Visual Question Answering | "In that video, what does the card say?" | video, file name, frame index, answer |
| **TRAKE** - Temporal Retrieval and Alignment of Key Events | "Where are these N moments, in order?" | video, file name, one frame index per event |

Every mode reports a file name and a frame index, so an answer can always be
checked against the source video.

## Project layout

```
temporal-video-search/
├── main.py                        entry point: python main.py <command>
├── cli/                           argparse subcommands, one function each
│   ├── commands.py
│   └── README.md
├── src/temporal_video_search/     the search engine (importable, no CLI dependency)
│   ├── config.py                  env-driven settings, .env loading
│   ├── store.py                   FAISS + SQLite per-collection index
│   ├── indexer.py / aic.py        build an index: scan a folder, or import AIC-25
│   ├── kis.py / vqa.py / trake.py the three search modes
│   ├── retrieval.py / temporal.py ANN recall, RRF fusion, windowed alignment
│   ├── embedder.py / rerank.py    SigLIP/CLIP embedding, cross-encoder rerank
│   ├── llm.py / query.py          NIM client, query rewriting
│   ├── audio.py                   speech transcription channel
│   ├── gpu.py                     VRAM arbitration for the local models
│   ├── api.py                     optional FastAPI wrapper (not required by the CLI)
│   └── README.md
├── data/                          runtime storage (git-ignored except this note)
│   ├── index/                     one folder per collection: frames.faiss + frames.sqlite
│   └── README.md
├── .env.sample                    copy to .env and fill in your API key
├── requirements.txt
└── pyproject.toml
```

Each folder holds its own `README.md` with the notes specific to it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.sample .env
# edit .env: set TVS_API_KEY to an NVIDIA NIM key (https://build.nvidia.com)
# — needed for query rewriting and for VQA/TRAKE's vision-model calls.
# KIS still works without a key: pass --no-llm to skip rewriting.

# Index a folder of videos. The scan first surveys the folder, prints an
# estimate of what it is about to do, and waits for a y/n answer.
python main.py scan --folder /path/to/videos

# See what came out of it
python main.py collections
python main.py videos --collection <collection-id-printed-above>

# Ask a question
python main.py search --collection <collection-id> --mode kis \
    --query "a man walks into a shop, then he pays at the counter"

# Save the winning frame(s) as JPEG and print the source video path
python main.py search --collection <collection-id> --mode kis \
    --query "..." --save-frames ./out --link
```

## Commands

```
status            model / GPU / index status
collections       list indexed collections
videos            list videos in one collection
optimize          rebuild a collection's vector index as HNSW
delete            delete a collection's index (source videos are untouched)
rerank-unload     drop the local reranker, free its VRAM

scan              survey a folder, show the estimate, then build a search index
scan-status       check progress of a scan / import / transcription job
scan-cancel       cancel a running job
transcribe        add the speech track of an indexed collection

aic-status        show what the AIC-25 corpus offers on disk
aic-import        import the pre-computed AIC-25 corpus as a collection

search            search a collection: KIS, VQA or TRAKE
frame             save one frame of a video as a JPEG
link              print the source file path of one video
```

Run `python main.py <command> --help` for a command's full option list.

### Scanning

`scan` does not start embedding straight away. It first walks the folder and
probes each file's container metadata, printing a progress line as it goes,
then prints what the scan would cost and asks for confirmation:

```
survey: 100%  240/240 files  interview_042.mp4

scan plan
  folder          : /path/to/videos
  collection      : videos-3f9a1c2b7de4
  videos found    : 240
  to index        : 31
  already indexed : 209 (skipped)
  new footage     : 02:41:20 (18.4 GB)
  sampling        : 1 fps, keeping about 80% after dedup
  frames to embed : about 7744
  device          : cuda (about 40 frames/s)
  estimated time  : about 00:04:31
  survey took     : 6.2s
  the estimate is a rough guide, not a measurement

Start the scan? [y/N]
```

Answer `y` to run it, anything else to stop before any model is loaded. The
survey only reads container metadata, so it costs seconds even on a corpus
that would take hours to index. When every video in the folder is already up
to date the scan says so and exits without asking.

The estimate multiplies new footage by the sampling rate, allows for the
frames dedup will drop, and divides by a per-device throughput figure. All
of those are configurable (`TVS_SCAN_KEEP_RATIO`, `TVS_SCAN_DECODE_RATE`,
`TVS_SCAN_EMBED_RATE_GPU`, `TVS_SCAN_EMBED_RATE_CPU`); if the numbers on your
machine come out consistently wrong, retune those rather than reading the
estimate as a measurement.

Pass `--yes` to skip the question in a script or a cron job. Without a
terminal to ask on, `scan` stops instead of starting unless `--yes` is given.

### Searching

```bash
# Known-Item Search
python main.py search --collection <c> --mode kis --query "..."

# Visual Question Answering
python main.py search --collection <c> --mode vqa \
    --query "a woman teaching others to cook: what is the title of the recipe?"

# TRAKE — one event per line
python main.py search --collection <c> --mode trake --query $'E1: chop the onions\nE2: add them to the pan\nE3: plate the dish'
```

Useful flags on `search`:

| Flag | Effect |
|---|---|
| `--top-k N` | how many results to return |
| `--no-llm` | skip LLM query rewriting (works offline, weaker recall) |
| `--no-rerank` | skip the cross-encoder rerank (KIS only) |
| `--no-audio` / `--no-objects` | disable the speech / object-detection channels |
| `--verify` | verify the top TRAKE result with a vision-model call |
| `--json` | print the raw result payload instead of a table |
| `--link` | print each result's source video path |
| `--save-frames DIR` | save each result's frame(s) as JPEG into `DIR` |

`frame` and `link` do the same two things for one specific frame, outside of
a search:

```bash
python main.py frame --collection <c> --video-id <v> --frame-idx 1234 --out shot.jpg
python main.py link  --collection <c> --video-id <v> --frame-idx 1234 --json
```

Videos are never copied — `link` prints the original path on disk (plus a
`file://` URI), so the result can be opened directly in any player.

## How it works

Up to three independent retrieval channels over the same videos — vision
always, speech once a collection has been transcribed, objects when the
corpus ships detections — funnelled from the whole collection down to a
handful of candidates before anything expensive runs.

```mermaid
flowchart TD
    F[folder scan\nsample frames, 1 fps] --> EMB[SigLIP 2 image embeddings]
    AIC[AIC-25 import\nshipped CLIP vectors] --> VEC[(FAISS vectors)]
    AIC --> DET[shipped detections] --> FTS1[(SQLite FTS5: objects)]
    EMB --> VEC
    SND[transcribe: PhoWhisper] --> FTS2[(SQLite FTS5: transcript)]

    Q[query] --> RW[LLM rewrite] --> QV[text vectors, one group per step]

    QV --> S1[stage 1: HNSW recall\nevery frame in the collection]
    VEC --> S1
    S1 --> S2[stage 2: shortlist ~60 videos\nrescore each one exactly]
    S2 --> S3[stage 3: cluster keyframes\nsliding windows, multi-query score\nordered dynamic-programming alignment]
    FTS2 --> S4[stage 4: RRF fusion]
    FTS1 --> S4
    S3 --> S4
    S4 --> S5[stage 5: cross-encoder rerank\nQwen3-VL-Reranker-2B, top ~5]

    S5 --> KIS[KIS: ranked moments]
    S5 --> VQA[VQA: rank + vision-model answer]
    S5 --> TRAKE[TRAKE: rank + DP alignment]
```

### Stage 1 — an approximate index, on purpose

Past ~20k frames an exact scan is the slowest thing in a search, so a
collection is rebuilt as an **HNSW** graph (`optimize`, or automatically at
the end of a scan or import). It is approximate — measured at **0.95 frame
recall@800** against the exact index on this corpus — and that is fine
because its only job is to decide *which videos to look at*. Every number
that reaches the ranking is recomputed exactly in stage 2.

### Stages 2-3 — score moments, not frames

Ranking used to pool every hit a video produced and take the best one. That
throws away the one thing video has that a photo album does not: time. Two
hits four seconds apart are one moment; the same two hits twenty minutes
apart are two coincidences.

```mermaid
flowchart LR
    A[video's keyframe hits] --> B[cluster into runs\nsplit on gaps > 12s]
    B --> C[slide 12s windows\nstride 4s, never cross a run]
    C --> D[score each window\npeak frame + mean of support frames]
    D --> E{multi-step query?}
    E -->|no| F[best window wins]
    E -->|yes| G[ordered DP: assign each step\nto a window, strictly increasing]
    G --> H[penalize disorder\ngap bound: 120s between steps]
```

So each shortlisted video is scored as a sequence (`temporal.py`):

1. **Cluster.** Keyframes split into runs wherever the gap between them
   exceeds 12s — a long gap is a shot cut, and a window must never straddle
   one.
2. **Slide.** Windows of 12s at a 4s stride, in seconds rather than frame
   count, because keyframe density varies wildly between a talking head and
   a montage.
3. **Score a window** as its peak frame plus the mean of a few supporting
   frames, so a window whose whole span looks like the query beats one lucky
   frame with nothing around it.
4. **Order.** When the query describes a sequence ("...then he pays at the
   counter"), steps are assigned to windows by an exact dynamic program that
   penalizes a video that only matches out of order, and bounds how far
   apart consecutive steps may land (120s) so "then" cannot pair with a shot
   twelve minutes later.

### Stage 5 — a cross-encoder, and who gets the GPU

Embedding similarity is a bi-encoder score: the query and the frame never
see each other, so semantically adjacent scenes score alike. Qwen3-VL
reads the query and the candidate's frames *together* and answers one
question — does this document satisfy this query — read straight off the
model's yes/no logits, one forward pass.

It is a 2B VL model that can share a small GPU with a resident chat model,
so `gpu.py` lets the two take turns: loading the reranker evicts a
registered host model first, and loading the host again releases the
reranker. With no host registered (the CLI's default), this is a no-op —
`gpu.py` only reports free VRAM.

### The speech and object channels

Most Known-Item queries describe what a clip is *about*, and for
documentary footage that lives in the narration rather than anything on
screen. Once a collection has been transcribed (`transcribe`), its speech
segments are searched with BM25 and fused with the visual ranking by
**Reciprocal Rank Fusion** — chosen over a weighted sum because the two
channels have no shared score scale, and RRF needs only the orderings, which
is exactly what each channel is trustworthy about.

Object detections (shipped with the AIC-25 corpus) work the same way, at a
lower weight and with no promotion: an object-only video is never
introduced into the results, since a single matching label is much weaker
evidence than a matching narration phrase.

```mermaid
sequenceDiagram
    participant U as user (CLI)
    participant K as kis.py / vqa.py / trake.py
    participant R as retrieval.py + temporal.py
    participant S as store.py (FAISS + SQLite)
    participant L as llm.py (NIM)

    U->>K: search --mode kis --query "..."
    K->>L: rewrite query (optional)
    L-->>K: paraphrases, steps, keywords
    K->>R: embed_query_steps
    R->>S: ANN recall (HNSW)
    S-->>R: frame hits
    R->>R: cluster, window, align (temporal.py)
    R->>S: search_speech / search_objects (FTS5)
    S-->>R: transcript / object hits
    R->>R: RRF fusion
    K->>K: rerank top candidates (optional)
    K-->>U: ranked results: video, frame_idx, timestamp, score
```

## Configuration

Every setting is overridable with an environment variable, prefixed `TVS_`
(see `.env.sample`). Defaults live in `src/temporal_video_search/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `TVS_EMBED_MODEL` | `google/siglip2-base-patch16-224` | embedding checkpoint |
| `TVS_FPS` | `1.0` | frame sampling rate |
| `TVS_SCAN_KEEP_RATIO` | `0.8` | share of sampled frames the estimate expects to survive dedup |
| `TVS_SCAN_DECODE_RATE` | `60.0` | seconds of video walked per wall second, for the estimate |
| `TVS_SCAN_EMBED_RATE_GPU` / `_CPU` | `40.0` / `5.0` | frames embedded per second, for the estimate |
| `TVS_DEDUP` | `0.985` | drop frames this similar to the last kept one |
| `TVS_RECALL` | `800` | frames retrieved per query variant |
| `TVS_ANN` | `auto` | `auto` \| `hnsw` \| `flat` — vector index policy |
| `TVS_ANN_MIN_FRAMES` | `20000` | frame count at which `auto` switches to HNSW |
| `TVS_TEMPORAL_CANDIDATES` | `60` | videos taken from ANN recall into exact temporal scoring |
| `TVS_CLUSTER_GAP` | `12.0` | seconds between keyframes that ends a run |
| `TVS_WINDOW` / `TVS_WINDOW_STRIDE` | `12.0` / `4.0` | sliding window length / stride, seconds |
| `TVS_ORDER_WEIGHT` | `0.5` | cost of matching a multi-step query out of order |
| `TVS_MAX_STEP_GAP` | `120.0` | longest gap allowed between consecutive steps, seconds |
| `TVS_RERANKER` | `qwen` | `qwen` \| `vlm` \| `off` |
| `TVS_RERANK_MODEL` | `Qwen/Qwen3-VL-Reranker-2B` | cross-encoder checkpoint |
| `TVS_PROVIDER` | `nvidia` | `nvidia` or `local` |
| `TVS_API_KEY` | *(none)* | NIM key — required for the `nvidia` provider |
| `TVS_TEXT_MODEL` | `meta/llama-3.1-8b-instruct` | query-rewrite model |
| `TVS_VLM` | `nvidia/nemotron-nano-12b-v2-vl` | vision model (VQA, verify) |
| `TVS_STT_MODEL` | `vinai/PhoWhisper-base` | speech model |
| `TVS_AUDIO_WEIGHT` | `1.3` | weight of the speech channel in RRF fusion |
| `TVS_OBJECT_WEIGHT` | `0.6` | weight of the object channel in RRF fusion |
| `TVS_INDEX_ROOT` | `data/index` | where indexes live |
| `TVS_AIC_ROOT` | `/mnt/new-volume/aichangellenge` | AIC-25 corpus root |
| `TVS_AIC_COLLECTION` | `aic25-b1` | collection the import writes to |

See `config.py` for the full list (temporal scoring, rerank, and AIC-corpus
knobs beyond what is shown here).

## Notes

* Scores are SigLIP/CLIP sigmoid-loss cosines and are small in absolute
  terms (~0.05-0.15). They rank reliably; do not read them as percentages.
* Videos are read from their original location — nothing is copied.
  Deleting a collection does not touch the videos.
* `TVS_API_KEY` (or `NVIDIA_API_KEY`) is required for LLM query rewriting
  and for VQA/TRAKE's vision-model calls. KIS with `--no-llm` needs neither.
* An AIC-25 import is append-only, like FAISS itself: re-running it skips
  videos already present; `--force` rebuilds the collection from scratch.
