# 0032: Any number of named stores

**Status:** accepted. **Date:** 2026-12-21.

**Context.** Store names were fixed to `personal` and `work`: `mem serve --store` refused any other
name, and so did the store file (`init_store`) and `vault.routes`. A memory for another purpose (a
research project, a second agent) had no place of its own short of a second server, which would load
the models a second time.

**Decision.** A store name is any `^[a-z][a-z0-9-]{0,31}$` (`mem.common.STORE_NAME`). `mem serve
--store <name>=<path>`, repeatable, mounts each at `/<name>/mcp` in the one server, over the one set of
loaded models. Stores stay strictly apart: each is its own SQLite file whose `meta.scope` is its
name, and nothing reads across files. With no `--store`, `mem serve` mounts `personal` and `work` as
before. `mem setup`, `mem client-config`, the harness registrations, `mem backup` and the vault's
default routes keep `personal` and `work` as their defaults; `vault.routes` may name any store. The
audit log names whichever stores are mounted. No config-file setting: the flags are the interface.

**Consequences.** A new store is one more `--store` flag and one more MCP registration on the client
(`http://<host>:8765/<name>/mcp`). It starts on the shipped gate when the config matches, like a new
`personal` store. Commands that default to the two stores (`mem backup`, `mem import`) need the
extra store named with `--store`. Existing stores and fingerprints are unchanged.

A token may be limited to stores: `mem token add <label> --store <name>` (repeatable) writes
`stores=<a,b>` on its token-file line, and a request with it to any other `/<store>/mcp` gets 403.
A token without the list (every token made before) may use every store. The OAuth consent page
refuses a store-limited token, since the connector it approves would reach every store.
