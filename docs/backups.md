# Backups and encryption

## Encryption at rest

The live stores are plain SQLite files. mem does not encrypt them itself, because `mem serve` starts
unattended and a key would have to sit on the same disk as the store. Use an encrypted disk instead:
full-disk LUKS (dm-crypt), or gocryptfs for the store folder. `mem doctor` reports the `at-rest` row
for the folder holding the stores (`~/.local/share/mem`):

```
[ok  ] at-rest: ... on dm-crypt (...)
[ok  ] at-rest: ... on gocryptfs (...)
[warn] at-rest: ... is NOT encrypted at rest (...)
```

It also warns when it cannot tell (no `findmnt` or `lsblk`, tmpfs). To make both a failure, set
`security: {at_rest_required: true}` in `config.yaml`; `mem doctor --allow-unencrypted` then turns it back
into a warning for one run and logs that to `~/.local/state/mem/doctor.jsonl`.

To encrypt the store folder without reinstalling, with gocryptfs (stop the server first):

```bash
systemctl --user stop mem
mkdir -p ~/.mem-cipher && gocryptfs -init ~/.mem-cipher        # keep the passphrase and master key in a password manager
mv ~/.local/share/mem ~/.local/share/mem.plain && mkdir ~/.local/share/mem
gocryptfs ~/.mem-cipher ~/.local/share/mem
cp -a ~/.local/share/mem.plain/. ~/.local/share/mem/
uv run --extra models mem doctor            # expect [ok  ] at-rest: ... on gocryptfs
systemctl --user start mem
shred -u ~/.local/share/mem.plain/*.db* && rm -r ~/.local/share/mem.plain
```

From now on the folder has to be mounted before `mem serve` starts; otherwise the server creates new empty
stores in the empty mount point. So stop it from starting by itself (`systemctl --user disable mem`; a later
`mem setup` enables it again) and after each login run
`gocryptfs ~/.mem-cipher ~/.local/share/mem && systemctl --user start mem`. `shred` cannot overwrite in place on
SSDs or copy-on-write filesystems, so the old plaintext may survive in free blocks; only full-disk
encryption from the start removes that risk.

## Encrypted backups

Backups are `VACUUM INTO` snapshots of each store (consistent while `mem serve` writes), encrypted with
AES-256-GCM under a per-file key derived from a key file. A wrong key, a flipped bit, reordered chunks
or a cut-off tail are all rejected. The `.mbk` files can go anywhere (a NAS, a USB disk, the cloud).

1. **Create the key, once.**

   ```bash
   uv run --extra models mem backup-key
   ```

   It writes `~/.config/mem/backup.key` (mode 600, 64 hex characters). **Copy it somewhere off this
   machine now.** Without it no backup can be restored, and a dead disk takes the key with it. Running
   it again refuses, because a new key would orphan every earlier backup. Every command refuses a key
   file that others can read.

2. **Back up.**

   ```bash
   uv run --extra models mem backup
   ls -l ~/.local/share/mem/backups/
   ```

   It covers `personal` and `work`. With more stores, name them all: `--store personal=<path> --store work=<path>
   --store research=<path>`, here and in the nightly unit below.

   One file per store, `<store>-<UTC timestamp>.mbk`, mode 600. By default the newest 14 per store are
   kept (`--keep`). Even an empty store is about 1.2 MB, because the vector index allocates its chunks
   up front.

3. **Nightly, with systemd.**

   ```bash
   cp deploy/mem-backup.service deploy/mem-backup-failed.service deploy/mem-backup.timer ~/.config/systemd/user/
   systemctl --user daemon-reload && systemctl --user enable --now mem-backup.timer
   systemctl --user start mem-backup.service && systemctl --user list-timers mem-backup.timer
   ```

   The timer runs at 03:30 local; a run missed while the machine was off runs at the next boot. The
   unit calls the `mem` that `mem setup` installed (`~/.local/bin/mem`). After the backup it runs
   `mem doctor`, so a pinned model removed by a cache cleanup is caught that night instead of at the
   next restart of `mem serve`. Any failure starts `mem-backup-failed.service`, a desktop notification
   (needs `notify-send`): the alert also comes when the backup went well and only the check failed.

   Optional extra `ExecStartPost=` lines in your copy of the service: `mem import <vault>` to keep
   imported notes current, and an off-machine copy of the new `.mbk` files (`rsync`, or an upload to
   object storage with credentials that may only write). Never keep the key next to the backups.

At most one day of writes is lost on a restore (the vault is its own source: re-import it).

## Restore

```bash
systemctl --user stop mem
cd ~/.local/share/mem && mkdir -p broken && mv personal.db personal.db-wal personal.db-shm broken/ 2>/dev/null; cd -
uv run --extra models mem restore ~/.local/share/mem/backups/personal-<stamp>.mbk --to ~/.local/share/mem/personal.db
uv run --extra models mem doctor --store ~/.local/share/mem/personal.db
systemctl --user start mem
```

`mem restore` decrypts into a **new** file (it refuses to overwrite) and verifies the sha256 and
SQLite's `integrity_check`. It also refuses while an old `-wal` or `-shm` file lies next to the target,
because SQLite would apply it to the restored store. On a new machine, first put the key back:
`install -m 600 /dev/stdin ~/.config/mem/backup.key`, paste the 64 hex characters, then Ctrl-D.

### Check that backups work (do this once, then monthly)

Restore each store to a scratch folder and compare its canonical dump with the live one:

```bash
systemctl --user stop mem
uv run --extra models mem backup
D=$(mktemp -d)
for s in personal work; do
  F=$(ls -1 ~/.local/share/mem/backups/$s-*.mbk | tail -1)
  uv run --extra models mem restore "$F" --to $D/$s.db
  uv run --extra models bench dump ~/.local/share/mem/$s.db --out $D/$s-live.jsonl
  uv run --extra models bench dump $D/$s.db --out $D/$s-restored.jsonl
  diff $D/$s-live.jsonl $D/$s-restored.jsonl && echo "$s: 0 diff lines"
done
systemctl --user start mem
rm -r $D        # holds plaintext copies of both stores
```

Pass: `0 diff lines` for both stores. A backup restored with a different key fails with
`cannot decrypt: wrong key or corrupted backup` and writes nothing.

| Message | Meaning | Do |
|---|---|---|
| `cannot read key file ...` | no key at `--key-file` | restore the key from your password manager |
| `... is readable by others (mode ...)` | key file is not mode 600 | `chmod 600 ~/.config/mem/backup.key` |
| `cannot decrypt: wrong key or corrupted backup` | other key, or damaged file | try the right key, otherwise an older `.mbk` |
| `backup is truncated` / `not a mem backup (bad magic)` | incomplete copy, or not a `.mbk` | use another copy |
| `... exists; restore only writes a new file` | `--to` exists | pick a new path, or move the old store aside |
| `... of an earlier ... are still in ...` | the old store's `-wal` or `-shm` file is next to `--to` | move it aside with the old store |
| `snapshot of ... failed integrity_check` | the live store is damaged; no backup was written | keep the last good `.mbk` files (they are not pruned on failure) and restore |
