# 0037: Access and secrets: connectors end with their token, `/models` checks the Host, notes are screened

**Status:** accepted. **Date:** 2026-12-22.

**Context.** An audit found doors that the documents said were closed.

**Decision.**
- An OAuth connector ([0014](0014-p7-auth-tls-rate-audit.md)) works only while the mem token that approved it
  exists and opens every store. Revoking the token ends the connector on its next request.
- `/models` checks the Host and Origin headers like the MCP routes (a web page could reach it through DNS
  rebinding) and refuses a body over 16 MiB.
- `link` notes and `forget` reasons go through the secret filter of `remember`
  ([0014](0014-p7-poisoning-quarantine-and-secret-filters.md)), and a forged `System:` line is found on any line.
- Names that differ in a number (`Postgres 15`, `Postgres 16`) are never merged as a typo.
- The recall output schema declares the list-mode fields the server already returned
  ([0023](0023-list-mode-tau-list-and-token-cap.md), [0024](0024-list-mode-paging.md)). Nothing is renamed or removed.

**Consequences.** A connector approved with a token that is gone stops working and has to be approved again. A
local tool that calls `/models` under another host name gets 421. A memory with a line starting `System:` is
quarantined until the person releases it.
