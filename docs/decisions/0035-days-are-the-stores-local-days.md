# 0035: `since`, `until` and the shown date are days in the store's zone

**Status:** accepted. **Date:** 2026-12-22.

**Context.** `nodes.date` holds the UTC day for a memory and a full timestamp for an imported note. The filters
compared it as text: `until=2026-06-01` left out every note of that day, and a memory saved in the evening west of
Greenwich counted as the next day.

**Decision.** The filters compare `valid_from`, the instant: `since` from the start of its local day, `until` to
the end of its local day, as `as_of` already does ([0028](0028-date-only-as-of-is-end-of-day.md)). Recall works
the shown day out from the same instant. A new memory's `nodes.date` is its local day.

**Consequences.** No stored row is rewritten: old rows filter and show correctly. `nodes.date` of older rows keeps
its old form, which `mem render`, `mem core` and `mem review` still print. In UTC nothing changes for memories.
