# CLAUDE.md

Guidance for Claude Code working in this repository. The detail lives in
`.claude/`; this file is the entry point.

- `.claude/conventions.md` - how code, terminal output and docs must look.
  The hard rule: no emoji, icons or decorative separator lines anywhere a
  human reads output.
- `.claude/architecture.md` - what each module owns and the invariants that
  hold across them.
- `.claude/commands.md` - what is installed, what is safe to run, what to ask
  about first.

Read those three before making a change; they exist so a session does not
have to read the whole project first. If a change makes one of them wrong,
fix the note in the same commit.
