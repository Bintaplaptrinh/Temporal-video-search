# cli/

The terminal layer. `main.py` at the project root builds an `argparse`
parser and dispatches to one function per subcommand here — nothing in this
folder implements retrieval itself, it only calls into
`src/temporal_video_search` and formats the result for a terminal.

- `commands.py` - one function per subcommand (`status`, `scan`,
  `aic-import`, `search`, `frame`, `link`, ...). Each function takes the
  parsed `argparse.Namespace` and prints to stdout; long-running jobs
  (`scan`, `aic-import`, `transcribe`) are polled with `_poll_job` and
  print a one-line progress bar until they finish.

Adding a command means adding one function here and one `sub.add_parser(...)`
block in `main.py` - the two stay next to each other by name so it is obvious
which parser belongs to which function.
