# 0038: The P3 read model is removed

**Status:** accepted. **Date:** 2026-12-22. Replaces point 2 of [0020](0020-p3-read-model-off-p2-gate-serves.md).

**Context.** [0020](0020-p3-read-model-off-p2-gate-serves.md) switched the learned read model off because it
returned nothing on 30 of 38 temporal questions, and kept the code as an experiment. Nothing has used it since,
and it was about 3,000 lines with its tests.

**Decision.**
- `readmodel.py`, `readfit.py`, `relphrase.py` and `subjectmask.py` are deleted, with
  `mem calibrate --objective` and `--require-masked`, and `bench read-gate-diagnose`.
- A config that says `read.p3_model: false` still loads. `true` is refused with a message, because the server would
  otherwise serve something else than the config asks for.
- Older gate files and record files still load; their read-model fields are ignored.
- `fp_all` still hashes `p3_model: false`, so no store's own gate loses its fingerprint.
- The conflict guard at read time (`readguard.py`, [0018](0018-read-time-conflict-guard.md)) stays, off by default.

**Consequences.** The P3 sections of the private runbooks describe commands that no longer exist; git history has them.
