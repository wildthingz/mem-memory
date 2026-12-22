# 0034: A store's own gate must be able to serve, and can be dropped for the shipped one

**Status:** accepted. **Date:** 2026-12-22.

**Context.** `mem calibrate` never fits the `list_model` that `read.list_mode` (on by default) needs. The
documented gate fit wrote such a gate into the stores; `mem serve` then refused to start, `mem doctor` said the
gate was fine, and because a store's own gate always wins ([0017](0017-shipped-serving-gate.md)) there was no way
back to the shipped one.

**Decision.** `gate.config_problems` is the one list of what a gate lacks for a config; `mem serve`, `mem doctor`
and `mem switch` all use it. `mem calibrate --store` refuses while list mode is on and names the missing steps.
`mem switch` without `--gate` drops the store's own gate, if the shipped one was fitted for the config. It takes
the exclusive store lock that `mem reembed` takes, because a running server would keep writing the old table.

**Consequences.** The default install needs no gate fit, and the guide says so. A script that ran
`mem calibrate --store` on a default config now fails with a message instead of breaking the server later.
`mem switch` needs the server stopped.
