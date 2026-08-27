# .claude/

Working notes for an AI assistant (Claude Code) on this repository. The point
of this folder is that a session can start work without re-reading the whole
project: everything here is the context that is not obvious from a single file.

| File | What it holds |
|---|---|
| `conventions.md` | House rules for code, terminal output and documentation. Read before writing anything. |
| `architecture.md` | Map of the codebase: what each module owns, and the invariants that hold across them. |
| `commands.md` | Commands worth running here, which ones are safe, and what the environment does and does not have installed. |
| `settings.json` | Permissions for the tools a session may use without asking. |

Keep these short and true. A note that has gone stale is worse than no note:
if a change here contradicts one of them, update the note in the same commit.
