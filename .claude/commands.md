# Commands and environment

## Environment as found

There is no virtual environment checked out in this working copy and the
heavy dependencies (`torch`, `cv2`, `faiss`, `transformers`) are not importable
from the default interpreter. Anything that imports the engine will fail with
`ModuleNotFoundError` until someone runs the quick start:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Check before assuming, and do not install packages without being asked.

## Verifying a change without the dependencies

Syntax and import-free logic can still be checked:

```bash
python -c "import ast; ast.parse(open('cli/commands.py').read())"
```

For behaviour, stub the missing modules into `sys.modules` before importing
the engine: fake `cv2`, `faiss`, `transformers` and `PIL`, and give `torch`
an object that works both as a decorator and as a context manager
(`inference_mode`, `no_grad`). That is enough to import `indexer` and
`cli.commands` and to exercise the survey, the estimate arithmetic and the
y/n prompt with `builtins.input` replaced. Keep such scripts in a scratch
directory, not in the repository.

## Safe to run

Read-only inspection: `git status`, `git diff`, `git log`, `grep`, `find`,
`ls`, `cat`, `sed -n`, and the read-only subcommands
`python main.py status | collections | videos | link | scan-status`.

## Ask first

- `python main.py scan` and `aic-import` - minutes to hours of GPU work.
  Never pass `--yes`; the confirmation exists so a human decides.
- `python main.py delete` - removes a collection's index.
- `python main.py transcribe` - loads a speech model and runs over every video.
- `pip install`, anything that writes outside the repository, `git commit`,
  `git push`.

## Never

Touch the source videos or anything under the AIC corpus root
(`/mnt/new-volume/aichangellenge` by default). The pipeline only ever reads
them. Do not commit `.env`, an index directory, or anything under `data/index/`.
