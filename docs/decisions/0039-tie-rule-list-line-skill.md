# 0039: No tie rule that silences nothing, a list line that asks for matches only, a current skill

**Status:** accepted. **Date:** 2026-12-22. Amends [0023](0023-list-mode-tau-list-and-token-cap.md) and the gate fit.

**Context.** An audit found three flaws in what the agent is shown:
- The gate's tie rule (`tau_high`, `gap`) stays silent when the best rows score about the same, so two equally
  good answers hid each other. On the tuning questions it never removed a wrong answer.
- List mode told the agent to list "every match below", although its low cut also lets near-matches through, so the
  count came out too high.
- The skill described the gate and a hidden-row line that the server no longer had.

**Decision.**
- When the fitted tie rule silences no tuning query, the fit writes it as off (`tau_high = tau_keep`, `gap = 0`).
  The shipped gate was fitted again from the same records: only the tie rule changed, and its scores on the tuning
  questions are the same.
- The list line is now `Check every row; count only those that match, one line each.`
- The skill (now v1) says what the gate does and that list mode includes near-matches.

**Consequences.** A store with its own gate keeps its tie rule until it is fitted again. The list line is part of what
the benchmark's answering model reads, so scores measured before this change belong to the earlier version
([benchmarks](../benchmarks.md)).
