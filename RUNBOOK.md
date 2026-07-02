# HP ZGX Demo Center — Run Notes (this device)

Operational notes for running the Demo Center on **`ZGX Nano`** (GB10, aarch64,
Ubuntu). Launched **on demand** — it does **not** auto-start and does **not**
need to survive reboots. Accessed **remotely** (no monitor attached).

- Repo location: `~/Projects/zgx-demo-center/demos/`  (all scripts run from here)
- **Required symlink:** `~/demos` → `~/Projects/zgx-demo-center/demos` (scripts hardcode `~/demos`; see below)

---

## Setup deltas — changes needed to install this way (Projects + headless)

The bundle assumes it lives at `~/demos` and runs on a Nano with a monitor. We
keep it in `~/Projects/` (for git) and run headless, which required two changes:

1. **Run the installer with `--skip-preflight`.** Preflight hard-stops on Chromium
   and `wmctrl`, which are display-only (the on-device fullscreen kiosk we don't
   use). `--skip-preflight` bypasses that gate; all the checks that matter (GPU,
   Docker, disk, network, Ollama) were separately confirmed green.
   ```bash
   bash ~/demos/install.sh --skip-preflight
   ```

2. **Create the `~/demos` symlink BEFORE installing / launching.** `install.py` is
   location-independent (`REPO_ROOT = __file__`-relative), but the **shell scripts
   are not** — `run_demos.sh` hardcodes `DEMO_DIR="$HOME/demos"` and
   `start_demo_center.sh` hardcodes `RUN_DEMOS="$HOME/demos/run_demos.sh"`. Without
   the symlink, install **Phase 5 fails** with
   `ERROR: zgx-demo-launcher.html not found in /home/<user>/demos`.
   ```bash
   ln -s ~/Projects/zgx-demo-center/demos ~/demos     # one-time
   ```
   It's just a pointer (real files stay in Projects); it dangles if Projects is
   moved/renamed (re-create it), and `rm ~/demos` removes only the pointer.

> Cleaner long-term alternative (not done, to keep the vendored HP scripts
> identical to their canonical repo): edit `run_demos.sh` / `start_demo_center.sh`
> to derive their dir from the script location instead of `$HOME/demos`.


---

## What's installed vs. what we skip

Running **headless**, we skip the on-device fullscreen "kiosk": Chromium,
`wmctrl`, the `start_demo_center.sh` wrapper, and the desktop icon. We use the
launcher web UI (**:8085**), the install API (**:8086**), and the per-demo Docker
stacks.

One-time heavy install (already done): miniforge/conda env `zgx`, Python deps,
Ollama models (`llama3.1:70b`, `nomic-embed-text`), native asset staging
(`~/yolov8s.onnx`, `~/zgx_videos`), TRT engine build (`~/yolov8s.trt`), and all
demo Docker images. Re-run with `bash demos/install.sh --skip-preflight`.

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

Two ways in, both over the tailnet — nothing to forward manually:

- **Direct (recommended):** browse to the device's tailnet address on **:8085**
  (`/zgx-demo-launcher.html`). Every server binds `0.0.0.0` and the launcher
  builds demo URLs from `window.location.hostname`, so all iframes ride the same
  connection.
- **VS Code Remote-SSH:** open the device in VS Code; it auto-forwards listening
  ports to your laptop, so you browse `http://localhost:8085/zgx-demo-launcher.html`
  and manage tunnels in the **Ports** tab.

Caveat (VS Code route only): via `localhost`, the launcher's iframes resolve to
`localhost:<demoport>`, so each demo's port must be forwarded too. VS Code
usually auto-detects a port when its container starts; if a demo iframe is blank,
add it manually in the Ports tab (see map below).

## Port map (authoritative — from launcher PORT_CONFLICTS / PORT_PATHS)

| Service      | Port         | Path                    | Notes                                  |
|--------------|--------------|-------------------------|----------------------------------------|
| Launcher UI  | 8085         | /zgx-demo-launcher.html |                                        |
| Install API  | 8086         | /health                 | FastAPI/uvicorn, SSE                   |
| pipeline     | 8088         | /                       | Pipeline Pulse                         |
| vision       | 8094         | /                       | YOLOv8s TRT                            |
| maritime     | 8000         | /                       | shares 8000                            |
| pharmacy     | 8000         | /                       | shares 8000                            |
| pii          | 8000 (+8083) | /app/                   | shares 8000                            |
| construction | 8091         | /                       |                                        |
| translation  | 8092         | /                       | manual "Load Models" click in the demo |
| medical      | 8090         | /                       | **disabled** — needs Reachy robot      |

> maritime / pharmacy / pii share **:8000** — only one of the three runs at a
> time; the launcher stops one before starting another on that port.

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
