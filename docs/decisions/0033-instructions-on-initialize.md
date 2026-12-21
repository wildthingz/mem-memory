# 0033: The recall and save rules sent on initialize

**Status:** accepted. **Date:** 2026-12-21.

**Context.** The rules for when to recall and what to save live in `skills/mem/SKILL.md`. A harness
that loads skills gets the file; any other client needed someone to paste `mem instructions`. An AI
that connects straight to the server (to the container, say) got only the tool descriptions. The text
also named `mem-personal` and `mem-work` in its store rules, which is wrong for a named store
([0032](0032-named-stores.md)) such as `research`.

**Decision.** Each MCP server `mem serve` mounts sends the `mem instructions --harness generic` text
as the `instructions` field of its `initialize` result, built once at start from the same SKILL.md
(`harnesses.instructions(..., store=<name>)`). For `personal` and `work` the text is unchanged. For
any other store, the Stores section says the client is connected to `mem-<name>` and should keep
what it saves to that store's purpose, and the header names only that server.

**Consequences.** About 2 KB more in every `initialize` reply. A client that passes server
instructions to its model needs no pasted text; skills and `mem instructions` work as before, and
their output for every harness is byte-identical. Clients that ignore `instructions` lose nothing.
