# mem in Docker

One container runs `mem serve` on the GPU and serves every store over HTTP. Anything that speaks MCP
over HTTP (Claude Code, another container, an agent on another machine) connects to
`http://<host>:8765/<store>/mcp` with a bearer token. Instead of `mem setup`, which sets mem up as a
systemd user service, the container holds everything in three volumes:

| Volume | Path | Holds |
|---|---|---|
| `data` | `/data` | the stores (`<name>.db`), `backups/`, the audit log |
| `config` | `/config` | `tokens`, `backup.key`, an optional `config.yaml` |
| `models` | `/models` | the Hugging Face cache (`HF_HOME`), a few GB |

Inside the container the default paths point at these volumes, so `mem token add`, `mem backup` and
`mem backup-key` need no path flags.

## Requirements

Docker with Compose v2, an NVIDIA GPU with at least 6 GB free VRAM, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) so
that containers can use the GPU. The image is about 6 GB, mostly PyTorch and CUDA.

## First start

In the `deploy/` folder of the repository (Compose finds `compose.yaml` there):

```bash
cd deploy
docker compose build
docker compose run --rm -e HF_HUB_OFFLINE=0 mem doctor --fetch   # 1. download the models once
docker compose run --rm mem token add laptop                     # 2. a token for the first client
docker compose up -d                                             # 3. serve
docker compose ps                    # healthy once the models are loaded (about a minute)
```

`mem serve` refuses to start without a token in `/config/tokens` and without the models, so do 1 and 2
first. After step 1 the container never goes online: `HF_HUB_OFFLINE=1` is set in `compose.yaml`.
The port is published on `127.0.0.1` only (`MEM_PORT` changes it: `MEM_PORT=9000 docker compose up -d`). The
stores are created on first use. Encryption at rest is the host's job: put Docker's data folder on an
encrypted disk (`mem doctor` inside the container cannot tell, and only warns).

## Adding a store

A store is one more `--store` line in `deploy/compose.yaml`'s `command`, any name of `a-z`, `0-9` and
`-` (up to 32 characters, starting with a letter):

```yaml
      - --store=research=/data/research.db
```

Then `docker compose up -d` restarts mem with it, served at `/research/mcp` over the same loaded models. Each
store is its own file; a memory saved in one is never returned by another. Remove a line to stop
serving a store (its file stays in `/data`).

## A token per client

Give every client its own token, so the audit log names it and you can revoke it alone:

```bash
docker compose exec mem mem token add work-laptop     # prints the token once; mem keeps only its hash
docker compose exec mem mem token list                # each label and the stores it may use
docker compose exec mem mem token revoke work-laptop  # takes effect on the next request
```

A token opens every store unless you limit it. For an AI that should see only one store, name it:

```bash
docker compose exec mem mem token add research-bot --store research   # repeat --store for more
```

That token gets `403` on any other store's `/<store>/mcp`. It also cannot approve the OAuth
connector, which would reach every store. To change a token's stores, revoke it and add it again.

New and revoked tokens apply without a restart.

## Connecting a client

On this machine, with the token in `MEM_TOKEN`:

```bash
claude mcp add --transport http --scope user mem-personal http://127.0.0.1:8765/personal/mcp \
  --header "Authorization: Bearer $MEM_TOKEN" --header "X-Mem-Host: $(hostname)"
```

One entry per store (`mem-work` at `/work/mcp`, and so on). `X-Mem-Host` is optional; it names the
client in the event log. Other harnesses take the same URL and header
([harnesses.md](harnesses.md)). The agent skill (`skills/mem/SKILL.md`) tells the agent when to recall
and what to save; copy it to wherever your harness reads skills. Each store also sends the same rules
as the MCP `instructions` on connect, written for that store.

From another container, put it on the same Docker network as `mem` and use
`http://mem:8765/<store>/mcp`. The server answers only the Host names it knows (a guard against DNS
rebinding): loopback and `mem` (`--allow-host=mem`). Add an `--allow-host` line for any other name
clients use; a name it does not know gets `421 Invalid Host header`.

## Backups

Once, make the backup key and keep a copy off this machine (without it no backup restores):

```bash
docker compose exec mem mem backup-key
docker compose exec mem cat /config/backup.key        # into your password manager
```

Then back up on a timer from the host, for example a cron line or a systemd timer running:

```bash
docker compose -f /path/to/mem/deploy/compose.yaml exec -T mem mem backup
docker compose -f /path/to/mem/deploy/compose.yaml cp mem:/data/backups/. ./mem-backups
```

`mem backup` writes an encrypted snapshot of each store to `/data/backups` (safe while serving) and
keeps the last 14. It covers `personal` and `work`; with more stores, name them all:
`mem backup --store personal=/data/personal.db --store work=/data/work.db --store research=/data/research.db`.
The `cp` puts a copy outside the volume (`mkdir -p mem-backups` first).

To restore, stop the server, move the old store aside and restore into its place:

```bash
docker compose down
docker compose run --rm --entrypoint sh mem -c 'mkdir -p /data/broken && mv /data/personal.db* /data/broken/'
docker compose run --rm mem restore /data/backups/personal-<stamp>.mbk --to /data/personal.db
docker compose up -d
```

`docker compose down` keeps the volumes. **`docker compose down -v` deletes them**: the stores, the tokens, the
backups in `/data/backups` and the backup key.

## Upgrade

Back up, then `git pull && docker compose build && docker compose up -d`. Stores are migrated when the new version
first opens them, and an older image then refuses them.

## From other machines

mem itself stays on `127.0.0.1`. To reach it from elsewhere, put an HTTPS front on the host and keep
the tokens on:

- **Tailscale.** `tailscale serve --bg --https=443 http://127.0.0.1:8765` on the host, then add the
  machine's MagicDNS name, `--allow-host=<machine>.<tailnet>.ts.net`, to the command. Clients use
  `https://<machine>.<tailnet>.ts.net/<store>/mcp`.
- **Any reverse proxy** (Caddy, nginx, Traefik) in front of `127.0.0.1:8765` or, on a shared Docker
  network, of `mem:8765`: add the public name with `--allow-host` and pass the `Authorization` header
  through. Proxy `/<store>/mcp` only; `/models` answers loopback peers only.

Do not publish port 8765 on `0.0.0.0`: plain HTTP would carry the tokens in clear text.

## Config

Without `/config/config.yaml` mem uses the built-in defaults the shipped gate was fitted on. To change
settings, put a `config.yaml` there (`docker compose cp config.yaml mem:/config/config.yaml`) and restart; see
[use.md](use.md#configuration). A changed model or retrieval setting needs a gate of its own, which the image cannot
fit (it has no benchmark data): [fit it from a checkout](install.md#fit-a-gate-for-a-changed-config), copy the file in and run `mem switch`
with the server stopped.
