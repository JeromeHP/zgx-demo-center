# HP ZGX Demo Center — Run Notes (this device)

Operational notes for running the Demo Center on **`ZGX Nano`** (GB10, aarch64,
Ubuntu). Launched **on demand** — it does **not** auto-start and does **not**
need to survive reboots. Accessed **remotely** (no monitor attached).

- Repo location: `~/Projects/zgx-demo-center/demos/`  (all scripts run from here)
- **Required symlink:** `~/demos` → `~/Projects/zgx-demo-center/demos` (scripts hardcode `~/demos`; see below)

---

## Setup delta — the `~/demos` symlink

We keep the repo in `~/Projects/` for git, but `run_demos.sh` and
`start_demo_center.sh` hardcode `$HOME/demos` (`install.py` doesn't). Create the
symlink **before installing** or Phase 5 fails with
`zgx-demo-launcher.html not found`:

```bash
ln -s ~/Projects/zgx-demo-center/demos ~/demos     # one-time
```

Re-create it if `~/Projects` moves. Fixing the scripts to derive their dir from
`$0` would remove the need, but diverges from the canonical HP scripts.


---

## What's installed vs. what we skip

Running **headless**, we skip the on-device fullscreen "kiosk": Chromium,
`wmctrl`, the `start_demo_center.sh` wrapper, and the desktop icon. We use the
launcher web UI (**:8085**), the install API (**:8086**), and the per-demo Docker
stacks.

One-time heavy install (already done): miniforge/conda env `zgx`, Python deps,
Ollama models (`llama3.1:70b`, `nomic-embed-text`), native asset staging
(`~/yolov8s.onnx`, `~/zgx_videos`), TRT engine build (`~/yolov8s.trt`), and all
demo Docker images. Re-run with `bash demos/install.sh` (~10 min when warm).

---

## Launch (on demand)

SSH into the device, then start the stack via the `~/demos` symlink (the script
expects that path):

```bash
cd ~/demos
bash run_demos.sh          # serves launcher :8085 + install API :8086
```

`run_demos.sh` runs in the foreground and prints the URLs; it kills anything
already on 8085/8086 first. To leave it running after you disconnect, start it
detached:

```bash
cd ~/demos
nohup bash run_demos.sh > ~/demo_center_run.log 2>&1 &
```

The individual demo containers are started/managed from the launcher UI
(Install / Launch buttons → the :8086 API drives `docker compose up`). They are
Docker containers, so they persist independently of `run_demos.sh`.

## Access

**Nothing needs forwarding.** Every server binds `0.0.0.0` and the launcher and
demo frontends derive their URLs from `window.location.hostname`, so all demo
and back-end ports ride whichever host you open the launcher on.

- **On-box** (monitor attached): `http://localhost:8085/zgx-demo-launcher.html`
- **Remote**: same path on the device's tailnet address — `run_demos.sh` prints
  the exact URL on startup. Use the raw tailnet IP if MagicDNS doesn't resolve.

> **Do NOT deliver demos through VS Code Remote-SSH auto-forwarding.** It only
> tunnels ports it *detects*, so it routinely misses demo ports and the back-end
> ports `8083`/`8191`/`8192` that demo frontends call directly — one missed port
> is a blank iframe or a dead demo. This is the "ports don't forward reliably"
> symptom. Use VS Code for editing and the terminal only.

## Port map (authoritative — from launcher PORT_CONFLICTS / PORT_PATHS)

| Service      | Port         | Path                    | Notes                                  |
|--------------|--------------|-------------------------|----------------------------------------|
| Launcher UI  | 8085         | /zgx-demo-launcher.html |                                        |
| Install API  | 8086         | /health                 | FastAPI/uvicorn, SSE                   |
| pipeline     | 8088         | /                       | Pipeline Pulse                         |
| spectrum     | 8089         | /                       | TRT jam classifier + 70B briefs        |
| vision       | 8094         | /                       | YOLOv8s TRT                            |
| maritime     | 8000         | /                       | shares 8000                            |
| pharmacy     | 8000         | /                       | shares 8000                            |
| pii          | 8000 (+8083) | /app/                   | shares 8000                            |
| ballistics   | 8093         | /                       | NAWSCL Aircraft Classification         |
| construction | 8091 (+8191) | /                       | back-end API on **8191**               |
| translation  | 8092 (+8192) | /                       | back-end API on **8192**; manual "Load Models" click in the demo |
| medical      | 8090         | /                       | **disabled** — needs Reachy robot      |

> maritime / pharmacy / pii share **:8000** — only one of the three runs at a
> time; the launcher stops one before starting another on that port.
>
> The parenthesised back-end ports (**8083**, **8191**, **8192**) are *not* in
> the launcher's `PORT_CONFLICTS` map. They resolve automatically when accessed
> as above; only a forwarding/proxy layer would need them enumerated.

## Stop / teardown

- Stop the launcher stack: `Ctrl+C` (foreground) or `kill` the `run_demos.sh`
  / `http.server` / `demo_install_server.py` PIDs (or `fuser -k 8085/tcp 8086/tcp`).
- Stop demo containers: `docker ps` then `docker stop <id>`, or `docker compose down`
  in the relevant `demos/<demo-dir>/`.
- The in-page **"Exit Demo Center"** button tears down the **entire** stack
  (servers + containers). Avoid clicking it remotely unless intended — you'd
  have to SSH back in and re-run `run_demos.sh`.

## Cautions

- Servers bind `0.0.0.0`, so they're reachable on the LAN too, not just the
  tailnet.
- Nothing here is enabled at boot — after a reboot, SSH in and run `run_demos.sh`
  again. Demo containers will also be down until launched from the UI (unless
  Docker's restart policy brought them back).
