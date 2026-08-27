# Conventions

## Terminal output, code and documentation

No decorative characters anywhere a human reads output: no emoji or icons, no
box-drawing characters, no separator runs of dashes or equals signs, no
arrows or symbols standing in for words. This covers printed CLI output,
source comments, commit messages and every README. Plain ASCII words and
ordinary punctuation only.

What that looks like in practice:

- Section headings in CLI output are a plain lower-case line, then indented
  `key : value` pairs. See `_print_scan_plan` in `cli/commands.py`.
- Progress is a rewritten single line: `label: 42%  12/28 files  name`.
- Markdown headings and table pipes are markdown syntax, not decoration, and
  stay. Do not add a horizontal rule as a visual divider.

## Python style

- `from __future__ import annotations` at the top of every module, then the
  standard-library imports, then third-party, then `temporal_video_search`.
- Type hints on every public function. `dict[str, Any]` payloads for anything
  that is printed or returned over HTTP, dataclasses for anything with state.
- Comments explain a decision, not a mechanism: why this threshold, why this
  order, what breaks otherwise. Match the density of the file being edited.
  The existing comments are the reference for tone.
- Errors the user can act on are raised as ordinary exceptions from the
  engine and turned into a message by `_die` in the CLI layer. The engine
  never prints, never calls `sys.exit`.

## Configuration

Every tunable number is a field on `SearchConfig` in `config.py` with an
environment override, never a literal at a call site. Note the helper
asymmetry: `_env_str` takes the full variable name (`_env_str("TVS_FPS", ...)`)
while `_env_int` and `_env_float` prepend `TVS_` themselves
(`_env_float("FPS", ...)`). Adding a knob means three edits: the field in
`config.py`, a line in `.env.sample`, and a row in the README table.

## Long or expensive operations

Anything that will run for minutes tells the user what it is about to cost
and asks first. `scan` is the model to copy: survey the work cheaply, print
the estimate, ask a y/n question, do nothing until the answer is yes. A
`--yes` flag skips the question for scripts, and a non-interactive stdin
counts as no rather than as yes.
