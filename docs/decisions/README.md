# Decision records

What was decided, when and why. A record is not rewritten when a later one overtakes it: the last column says
what holds today. Five numbers are used twice, so link by file name.

| No. | Decision | Today |
|---|---|---|
| [0001](0001-spike-and-doctor-packaging.md) | packaging of the P1 spike and `mem doctor` | accepted; `mem doctor`'s checks have grown since |
| [0002](0002-config-yaml-and-pyyaml.md) | `config.yaml` loader, PyYAML, and contract files | accepted; sections added by later records |
| [0003](0003-p1-store-read-write-core.md) | P1 store, remember, recall and get | accepted; the read path is now 0005, 0023, 0030 and 0031 |
| [0004](0004-mem-serve-transport-and-bench-fixes.md) | mem serve, MCP SDK, sessions, and fixes to the P1 suites | accepted |
| [0005](0005-p2-gate-calibrate-switch.md) | P2 read path: reranker, gate, calibrate, refuse-on-mismatch, reembed/switch | accepted |
| [0006](0006-reembed-model-access.md) | model access for CLI tools — `/models` on `mem serve`, and the reembed exception to D5 | accepted; the models now hold about 6 GB, not 5 |
| [0007](0007-p3-benchmarks-syn-and-definitions.md) | P3 write benchmarks: SYN, metric definitions and what the harness does not assume | accepted |
| [0007](0007-p3-resolver-conflicts-chains.md) | P3 write path: resolver, conflict candidates, chains | accepted |
| [0008](0008-p3-link-forget-subjects.md) | P3 `link`, `forget`, `subjects` | accepted |
| [0009](0009-floors-rule-joint-thresholds.md) | τ_keep, τ_high and g by the "floors" rule (strictest setting meeting all five P2 tune targets) | accepted |
| [0010](0010-p4-import-mapping-routing.md) | P4 import mapping, routing (Q3) and the frozen mini-vault | accepted |
| [0011](0011-p4-importer-implementation.md) | P4 importer: parser, ids, link resolution, edge cases | accepted |
| [0011](0011-p4-render-and-git-mirror.md) | P4 render layout, jinja2, and the git mirror | accepted |
| [0012](0012-p4-benchmarks-pg-and-importer-checks.md) | P4 benchmarks: PG-v1 definitions, B-R3 / DR-4, the importer checks, V5k | accepted |
| [0013](0013-pg-v1-claude-judge-no-work-notes.md) | PG-v1 is judged by Claude with a blind kappa check, and holds no work-store content | accepted |
| [0014](0014-p7-auth-tls-rate-audit.md) | P7 auth: bearer tokens everywhere, TLS by `tailscale serve`, owner-consent OAuth | accepted |
| [0014](0014-p7-poisoning-quarantine-and-secret-filters.md) | P7 poisoning quarantine, provenance weighting and secret/injection filters on `remember` | accepted |
| [0015](0015-p7-live-stores-on-encrypted-disk.md) | Live stores rely on full-disk encryption, not SQLCipher; `mem doctor` fails without it | accepted |
| [0016](0016-per-node-cap-4.md) | Default per-node cap 2 → 4 (new fingerprint) | accepted |
| [0017](0017-conflict-counterpart-latest-in-chain-open-signal.md) | An update's gold counterpart is the latest member of its chain, and `open` is that store signal | accepted |
| [0017](0017-shipped-serving-gate.md) | The serving gate fitted on public data ships as package data | accepted |
| [0018](0018-read-time-conflict-guard.md) | A read-time conflict guard hides the earlier of a conflicting same-subject pair in recall's final set | accepted, switched off by default |
| [0018](0018-second-machine-and-setup-interface.md) | A full install per machine, remote access over MCP, and the setup interface | proposed; built since as `mem setup` and `mem setup --remote` |
| [0019](0019-conflict-scorer-same-type-feature.md) | The conflict scorer gets `same_type`, the store's own memory type, as a feature | accepted |
| [0020](0020-p3-read-model-off-p2-gate-serves.md) | The P3 read model is off by default; the serving gate is the P2 floors gate plus the conflict model | accepted; the read model itself was removed by 0038 |
| [0021](0021-resolve-relative-dates-at-ingest.md) | Relative dates resolved at ingest as a derived annotation (MEM2-192) | in force: on by default since Round 9 (the record says off) |
| [0022](0022-whole-session-vector-leg.md) | Whole-session vectors and a session leg in RRF (MEM2-195) | accepted, switched off by default |
| [0023](0023-list-mode-tau-list-and-token-cap.md) | List-everything-then-count mode: its own cut `tau_list` and its own token cap | in force: on by default |
| [0024](0024-list-mode-paging.md) | Coverage mode: list mode paged behind a continuation token | proposed, switched off by default |
| [0025](0025-local-reranker-and-embedder-candidates.md) | Local reranker and embedder candidates behind config (option F) | in force for the embedder; the reranker candidates are not used |
| [0026](0026-two-endpoint-query-splitting.md) | Two-endpoint query splitting: a pool, a rerank and a gate per sub-query (MEM2-213) | accepted, switched off by default |
| [0027](0027-new-name-checks-existing-entities.md) | `new:<type>:<Name>` checks existing entities of any type first (MEM2-256) | accepted; the fingerprint it quotes is an older default |
| [0028](0028-date-only-as-of-is-end-of-day.md) | A date-only `as_of` on a read means the end of that day (MEM2-265) | accepted |
| [0029](0029-judge-reply-guard-first-yes-no-token.md) | The B-E1 judge: 64 tokens, the first yes/no token, unparsed replies flagged (MEM2-269) | accepted |
| [0030](0030-round-level-list-fill.md) | Round-level list fill in list mode (`read.list_fill`) | in force: 16 rows by default |
| [0031](0031-anchored-window-gate-boost.md) | Anchored-window boost at the gate: a soft date signal, never a filter (MEM2-266) | in force: on by default |
| [0032](0032-named-stores.md) | Any number of named stores | accepted |
| [0033](0033-instructions-on-initialize.md) | The recall and save rules sent on initialize | accepted |
| [0034](0034-stores-keep-their-own-gate-only-when-it-can-serve.md) | A store's own gate must be able to serve, and can be dropped for the shipped one | accepted |
| [0035](0035-days-are-the-stores-local-days.md) | `since`, `until` and the shown date are days in the store's zone | accepted |
| [0036](0036-import-stops-before-a-mass-delete.md) | The vault import stops before it deletes most of a store's notes | accepted |
| [0037](0037-tighter-doors.md) | Access and secrets: connectors end with their token, `/models` checks the Host, notes are screened | accepted |
| [0038](0038-p3-read-model-removed.md) | The P3 read model is removed | accepted |
| [0039](0039-tie-rule-list-line-skill.md) | No tie rule that silences nothing, a list line that asks for matches only, a current skill | accepted |
