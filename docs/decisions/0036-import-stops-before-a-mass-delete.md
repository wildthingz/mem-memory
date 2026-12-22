# 0036: The vault import stops before it deletes most of a store's notes

**Status:** accepted. **Date:** 2026-12-22.

**Context.** A note missing from the vault is deleted from recall. Importing an empty folder, a disk that was not
mounted, a subfolder or another vault therefore deleted everything. A note whose route pointed to a store that the
run had not opened vanished from its old store and appeared in none.

**Decision.** When more than half of a store's imported notes are gone, the import stops before it writes and asks
for `--allow-deletes`. A note routed to a store that is not open stops the run and names the `--store` to add.

**Consequences.** An unattended import can fail where it used to go on: after a real clean-up of more than half
the notes, run it once by hand with the flag. Smaller losses still go through without a question.
