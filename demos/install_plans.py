#!/usr/bin/env python3
"""
HP ZGX Nano — Demo Center install plans (shared data module).

Single source of truth for the per-demo install/launch/teardown/discovery
metadata. Imported by both demo_install_server.py (the SSE install server)
and install.py (the install orchestrator) so they never diverge.

This module is PURE DATA — it defines no behavior and intentionally imports
nothing from demo_install_server.py (avoids a circular import).

Two optional keys carry hardware requirements. Both are read with .get(), so
every existing consumer ignores them:

  "requires": {"profiles": [...]}   accelerator profiles this demo can run on
                                    (zgx_hardware.detect()["profile"]). Absent
                                    means "runs anywhere". A demo whose
                                    requirement is unmet is SKIPPED with a
                                    reason by install.py rather than attempted
                                    and failed -- on an AMD box the nvcr.io
                                    NVIDIA containers cannot run at all, and
                                    reporting that as a failure buries the
                                    demos that did install.

  "profiles": {"<profile>": {...}}  per-profile overrides merged over the base
                                    plan (currently "steps").
"""

# ── Install sequences per demo ─────────────────────────────────────────────
INSTALL_PLANS = {
    "pharmacy": {
        "name": "Clinical Drug Interaction Analysis",
        "dir": "healthcare-pharmacy-containerized-docker",
        "steps": [
            {"label": "Source vendored — no clone needed", "cmd": "echo 'Source vendored in monorepo — skipping upstream clone.'"},
            {"label": "Downloading model (~28GB — Mixtral-8x7B Q4)", "cmd": "cd {dir} && bash ./download_models.sh",
             "heartbeat": {"label": "pharmacy model", "path": "{dir}/models", "total_gb": 28}},
            # Register the downloaded GGUF with Ollama as 'medical-mixtral' (host-level;
            # the backend reads OLLAMA_MODEL=medical-mixtral from host Ollama). Idempotent:
            # skipped if 'ollama list' already shows it. cd {dir} so the Modelfile's
            # relative `FROM ./models/medical-ft-mixtral-q4` resolves.
            {"label": "Registering Ollama model (medical-mixtral)", "cmd": "ollama list | grep -q '^medical-mixtral' || (cd {dir} && ollama create medical-mixtral -f Modelfile.medical)"},
            {"label": "Building Docker container (thin FastAPI client — inference is host Ollama)", "cmd": "cd {dir} && docker compose build"},
        ],
        "launch_cmd": "cd {dir} && bash ./start.sh -d",
        "port": 8000,
        "health_url": "http://localhost:8000/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["pharmacy", "healthcare", "drug"]},
        # Host Ollama models this demo loads, beyond any readiness_check model.
        # /stop unloads them (unless another running demo uses one), so stopping
        # the demo leaves nothing resident: mixtral for answers, nomic for RAG.
        "ollama_models": ["medical-mixtral", "nomic-embed-text"],
    },
    "pii": {
        "name": "PII Redaction Agent",
        "dir": "pii-demo-containerized-docker",
        "steps": [
            # The GLiNER2 PII detector (~1.2GB, Apache-2.0) runs on CPU inside the
            # container; _dl_models.py is the single source of truth for which
            # files. snapshot_download is itself idempotent.
            {"label": "Downloading GLiNER2 PII detector (~1.2GB)", "cmd": "cd {dir} && $HOME/miniforge3/envs/zgx/bin/python3 _dl_models.py",
             "heartbeat": {"label": "PII detector", "path": "{dir}/models", "total_gb": 1.2}},
            # The agent model is shared with Grant Machine: skip the 22GB pull
            # when it is already there.
            {"label": "Pulling agent model (~22GB, shared with Grant Machine — qwen3.6:35b)",
             "cmd": "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"},
            # Always rebuild before launch: `docker compose up` without --build
            # silently reuses whatever image already exists.
            {"label": "Building Docker container", "cmd": "cd {dir} && mkdir -p my-documents && docker compose build"},
        ],
        # mkdir first: Docker would create the "My documents" mount as root.
        "launch_cmd": "cd {dir} && mkdir -p my-documents && docker compose up -d",
        "port": 8000,
        "port_path": "/app/",
        "health_url": "http://localhost:8000/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["pii"]},
        "readiness_check": {
            "files": [
                "~/demos/pii-demo-containerized-docker/backend/main.py",
                "~/demos/pii-demo-containerized-docker/models/gliner2-pii/model.safetensors",
            ],
            "ollama_model": "qwen3.6:35b",
            "path": "~/demos/pii-demo-containerized-docker",
        },
    },
    "isr": {
        "name": "Multi-Domain ISR Analyst",
        "dir": "defense-isr",
        # Replaces two demos: Maritime (vLLM + Qwen3-VL-8B FP8 on :8000, a 3-5 min
        # cold start) and NAWSCL aircraft classification (this thin Ollama
        # client). One vision model, four branch profiles, auto-routing.
        "steps": [
            {"label": "Pulling vision model (~6GB — qwen2.5vl:7b)", "cmd": "ollama pull qwen2.5vl:7b"},
            {"label": "Building Docker container", "cmd": "cd {dir} && docker compose build"},
        ],
        "launch_cmd": "cd {dir} && bash ./start.sh -d",
        "port": 8093,
        "port_path": "/",
        "health_url": "http://localhost:8093/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["isr-analyst"]},
        "readiness_check": {
            "files": ["~/demos/defense-isr/backend/main.py"],
            "ollama_model": "qwen2.5vl:7b",
            "path": "~/demos/defense-isr",
        },
    },
    "spectrum": {
        "name": "Spectrum Duel — AI Electronic Warfare",
        "dir": "ew-spectrum-duel",
        # Native demo: runs under the zgx env python (see start_demo_8089.sh), so
        # its imports must be installed INTO that env. ew_engine/ew_infer need
        # numpy + pycuda + tensorrt; ew_hw.py needs pynvml; ew_demo.py needs
        # httpx. Pins match ai-vision's clean-box validated set deliberately —
        # both native TRT demos share one env, so they must not drift apart.
        #
        # The third step is the interesting one: it TRAINS the jam classifier
        # from scratch on this box (pure numpy, no torch, no ONNX) and then
        # builds the FP16 engine straight through the TensorRT network-definition
        # API. Because it runs under the SAME env python as the runtime, the
        # build-TRT == runtime-TRT invariant holds by construction. Measured on
        # GB10: ~4-6 min cold (a 2-channel net over a training set that now
        # includes straddling tiles), under 2 s warm. Idempotent on TWO tests:
        # the engine must still deserialize under the current TensorRT AND the
        # weights must carry the current ew_train.DATA_VERSION, so a physics or
        # tile-format change forces a retrain instead of silently keeping a
        # model trained on the old world.
        "steps": [
            {"label": "Installing EW deps into zgx env (numpy, pycuda, tensorrt, pynvml, httpx — pycuda compiles from source on aarch64; slow is normal)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 --extra-index-url https://pypi.nvidia.com numpy==2.4.6 pycuda==2026.1 tensorrt-cu13==10.15.1.29 pynvml httpx"},
            {"label": "Verifying EW imports (numpy, pycuda, tensorrt, pynvml, httpx)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import numpy, pycuda.driver, tensorrt, pynvml, httpx; print(\"ew imports OK — numpy\", numpy.__version__, \"| tensorrt\", tensorrt.__version__)'"},
            {"label": "Training jam classifier on-device + building FP16 TensorRT engine (~4–6 min)", "cmd": "cd {dir} && $HOME/miniforge3/envs/zgx/bin/python3 ew_train.py"},
        ],
        "launch_cmd": "bash $HOME/demos/ew-spectrum-duel/start_demo_8089.sh",
        "port": 8089,
        "port_path": "/",
        "health_url": "http://localhost:8089/api/status",
        "log_file": "ew_spectrum_demo.log",
        # process_pattern (not port_kill): same load-race as AI Vision and
        # Pipeline Pulse — ew_demo.py deserializes the TRT engine and warms
        # llama3.1:70b before it binds :8089, so an Exit-while-loading would
        # orphan a process a port-kill cannot see. The name is unique; port 8089
        # is still added as a fallthrough by both teardown paths.
        "teardown_strategy": {"type": "process_pattern", "patterns": ["ew_demo.py"]},
        "discovery": {"type": "port_probe"},
        # Runs anywhere: ew_infer.py tiers TensorRT -> numpy -> heuristic and
        # labels the live tier in the UI, so a box without CUDA degrades
        # honestly instead of failing.
        "profiles": {
            "amd-rocm": {"steps": [
                {"label": "Installing EW deps into zgx env (numpy, httpx — no TensorRT on ROCm)",
                 "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 numpy==2.4.6 httpx"},
                {"label": "Verifying EW imports (numpy, httpx)",
                 "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import numpy, httpx; print(\"ew imports OK — numpy\", numpy.__version__)'"},
                {"label": "Training jam classifier on-device (numpy tier — no TensorRT engine built)",
                 "cmd": "cd {dir} && EW_FORCE_CPU=1 $HOME/miniforge3/envs/zgx/bin/python3 ew_train.py"},
            ]},
        },
        "readiness_check": {
            "files": [
                "~/demos/ew-spectrum-duel/ew_demo.py",
                "~/demos/ew-spectrum-duel/ew_demo.html",
                "~/demos/ew-spectrum-duel/models/jammer_cls.trt",
                "~/demos/ew-spectrum-duel/models/jammer_cls.npz",
            ],
            "ollama_model": "llama3.1:70b",
            "path": "~/demos/ew-spectrum-duel",
        },
    },
    "pipeline": {
        "name": "Pipeline Pulse — O&G AI Monitoring",
        "dir": "pipeline-pulse",
        # Native demo: runs under the zgx env python (see start_demo_8088.sh), so its
        # imports must be installed INTO that env. pipeline_pulse_v6.py imports httpx
        # (already a global zgx dep) + pynvml (GPU telemetry). Installed here so the
        # orchestrator/launcher provision them; --timeout/--retries ride out slow
        # aarch64 wheel fetches. Then verify the imports actually resolve in-env.
        "steps": [
            {"label": "Installing pipeline deps into zgx env (httpx, pynvml)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 httpx pynvml"},
            {"label": "Verifying pipeline imports (httpx, pynvml)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import httpx, pynvml; print(\"pipeline imports OK\")'"},
        ],
        "launch_cmd": "bash $HOME/demos/pipeline-pulse/start_demo_8088.sh",
        "port": 8088,
        # A real HTTP check, not a bare TCP connect: the app binds :8088 only
        # after its Ollama warm-up, and /api/status is the cheapest 200 it serves.
        "health_url": "http://localhost:8088/api/status",
        # start_demo_8088.sh redirects the demo's own stdout/stderr here, so this
        # is the only place a startup crash is recorded. /demo_log serves it.
        "log_file": "pipeline_pulse_demo.log",
        # process_pattern (not port_kill): same architecture/load-race as AI Vision
        # — a single nohup python (pipeline_pulse_v6.py) that warms up llama3.1:70b
        # before binding :8088, so Exit-while-loading could orphan it. The name is
        # unique, so pkill-by-name is safe; port: 8088 stays as fallthrough.
        "teardown_strategy": {"type": "process_pattern", "patterns": ["pipeline_pulse_v6.py"]},
        "discovery": {"type": "port_probe"},
        "readiness_check": {
            "files": [
                "~/demos/pipeline-pulse/pipeline_pulse_v6.py",
                "~/demos/pipeline-pulse/pipeline_pulse_v6.html",
            ],
            "ollama_model": "llama3.1:70b",
            "path": "~/demos/pipeline-pulse",
        },
    },
    "vision": {
        "name": "AI Vision — Real-Time Object Detection",
        "dir": "ai-vision",
        # Native demo: runs under the zgx env python (see start_demo_8094.sh), so its
        # imports must be installed INTO that env. vision_engine.py imports cv2 +
        # numpy + pycuda + tensorrt; vision_hw.py uses pynvml. Pins match the clean-box
        # validated set; tensorrt-cu13 comes from NVIDIA's index. opencv is the HEADLESS
        # build only (no GUI/X deps). pycuda compiles from source on aarch64 — SLOW is
        # NORMAL, hence --timeout 60 --retries 10. The engine itself is built AFTER this
        # step using THIS env's tensorrt so build==runtime TRT.
        #
        # Steps 3-4 stage the model and build its engine HERE as well as in
        # install.py Phases 4/4b, so the launcher's Install button alone can bring
        # a box onto a new model (the readiness check names the engine). Both are
        # idempotent: the ONNX is extracted only if missing, and build_engine.py
        # skips when the on-disk engine already deserializes -- so the CLI path
        # pays nothing twice.
        "steps": [
            {"label": "Installing vision deps into zgx env (opencv-headless, numpy, pycuda, tensorrt — pycuda compiles from source on aarch64; slow is normal)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 --extra-index-url https://pypi.nvidia.com opencv-python-headless==4.13.0.92 numpy==2.4.6 pycuda==2026.1 tensorrt-cu13==10.15.1.29 pynvml"},
            {"label": "Verifying vision imports (cv2, numpy, pycuda, tensorrt, pynvml)", "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import cv2, numpy, pycuda.driver, tensorrt, pynvml; print(\"vision imports OK — cv2\", cv2.__version__, \"| numpy\", numpy.__version__, \"| tensorrt\", tensorrt.__version__)'"},
            {"label": "Staging the YOLO26s-seg model (~/yolo26s-seg.onnx, from assets/)",
             "cmd": "test -f $HOME/yolo26s-seg.onnx || tar xzf {dir}/../assets/yolo26s-seg-onnx.tar.gz -C $HOME"},
            {"label": "Building the YOLO26s-seg FP16 TensorRT engine (~15–20 min the first time; skipped when already built)",
             "cmd": "cd {dir} && $HOME/miniforge3/envs/zgx/bin/python3 build_engine.py"},
            {"label": "Pulling alert-brief model (~22GB — qwen3.6:35b, shared with Wildfire, Grant and PII)",
             "cmd": "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"},
        ],
        "launch_cmd": "bash $HOME/demos/ai-vision/start_demo_8094.sh",
        "port": 8094,
        "health_url": "http://localhost:8094/api/status",
        "log_file": "vision_demo.log",
        # process_pattern (not port_kill): the backend loads a TRT engine + 70B
        # model for ~tens of seconds before it binds :8094. A port-kill can't hit a
        # process that hasn't bound its port yet, so Exit-while-loading orphaned the
        # backend (held 1.4 GiB GPU). pkill-by-name catches it regardless of bind
        # state; the declared port: 8094 is still added as a fallthrough by both
        # teardown paths, so this is belt-and-suspenders.
        "teardown_strategy": {"type": "process_pattern", "patterns": ["vision_demo.py", "vision_frontend.py"]},
        "discovery": {"type": "port_probe"},
        # Runs anywhere: vision_backends.py picks TensorRT when an engine and a
        # CUDA context are available, else ONNX Runtime against the same
        # ~/yolo26s-seg.onnx the engine is built from. The UI names the live tier.
        "profiles": {
            "amd-rocm": {
                "steps": [
                    # Split from one chained command. It was written as
                    #   A && B || C
                    # which, if A (opencv+numpy) failed, still ran C -- leaving the
                    # env with onnxruntime but no cv2, and vision_demo.py dying on
                    # `import cv2` with the pip failure long since scrolled away.
                    # Two steps, so a failure is attributable to the right one.
                    {"label": "Installing vision deps into zgx env (opencv-headless, numpy)",
                     "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 opencv-python-headless==4.13.0.92 numpy==2.4.6"},
                    # The GPU-accelerated ONNX Runtime, from AMD's own wheel index.
                    #
                    # This was `pip install onnxruntime-rocm || pip install
                    # onnxruntime`, which on a stock pip always took the second
                    # branch: AMD does not publish to PyPI. The demo then ran
                    # detection on CPU while everything reported success.
                    #
                    # The script picks the index matching the installed ROCm and the
                    # right package for that line -- they rename at 7.1 -- and then
                    # checks what onnxruntime ACTUALLY reports, because a wheel can
                    # install cleanly and still leave you on CPU.
                    {"label": "Installing ONNX Runtime for ROCm (GPU detection provider)",
                     "cmd": "bash {dir}/../scripts/install_onnxruntime_rocm.sh"},
                    {"label": "Verifying vision imports + ONNX Runtime providers",
                     "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import cv2, numpy, onnxruntime as ort; print(\"vision imports OK — cv2\", cv2.__version__, \"| providers\", ort.get_available_providers())'"},
                    {"label": "Staging the YOLO26s-seg model (~/yolo26s-seg.onnx, from assets/)",
                     "cmd": "test -f $HOME/yolo26s-seg.onnx || tar xzf {dir}/../assets/yolo26s-seg-onnx.tar.gz -C $HOME"},
                {"label": "Pulling alert-brief model (~22GB — qwen3.6:35b, shared with Wildfire, Grant and PII)",
                 "cmd": "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"},
                ],
                # The .trt engine is never built on ROCm (install.py Phase 4b skips
                # it deliberately); the ONNX it would have been built from is what
                # actually runs. Requiring the .trt here pinned the card at
                # "Needs Setup" no matter how many times it was installed.
                "readiness_check": {
                    "files": [
                        "~/yolo26s-seg.onnx",
                        "~/zgx_videos/video1.mp4",
                        "~/demos/ai-vision/vision_demo.py",
                    ],
                    "ollama_model": "qwen3.6:35b",
                    "path": "~/demos/ai-vision",
                },
            },
        },
        "readiness_check": {
            "files": [
                "~/yolo26s-seg.trt",
                "~/zgx_videos/video1.mp4",
                "~/demos/ai-vision/vision_demo.py",
            ],
            "ollama_model": "qwen3.6:35b",
            "path": "~/demos/ai-vision",
        },
    },
    "grant": {
        "name": "Grant Machine — Agentic Grant Writing",
        "dir": "grant-machine",
        # Native demo: runs under the zgx env python (see start_demo_8095.sh).
        # Unlike the other native demos this one needs almost nothing installed —
        # the env already carries 13 of its 14 pyproject deps at the exact required
        # versions (fastapi, uvicorn, httpx, openai, pypdf, rank-bm25, sse-starlette,
        # bs4, jsonschema, psutil, pyyaml, python-multipart), so only markdownify and
        # reportlab are genuinely missing and pydantic is one patch short. reportlab
        # writes the run packet PDF (app/packet.py) — BSD-licensed, pure-Python wheel,
        # so no build step on aarch64 and it clears the demo's own license audit.
        #
        # openai is deliberately NOT bumped to the pyproject floor of 3.x: every API
        # this app uses (chat.completions.create, extra_body, stream_options,
        # parallel_tool_calls, the APITimeoutError/APIConnectionError/APIStatusError
        # hierarchy) exists in the 2.29.0 already installed, and this env is shared
        # with the vision/TRT demos — a major-version bump there is risk with no
        # upside. The floor in pyproject.toml was lowered to match.
        #
        # The third step is the load-bearing one: it proves this box's Ollama
        # actually satisfies the agent's endpoint contract (E1-E12 — tool calls,
        # streaming tool calls, thinking on AND off) before the demo is declared
        # installed. That check is why config sets thinking_control=reasoning_effort:
        # Ollama ignores chat_template_kwargs, so the llama.cpp default silently
        # produces an agent that never shows its reasoning and whose drafter/reviewer
        # profiles think when they must not.
        "steps": [
            # Installs the FULL runtime dependency set from pyproject.toml, not a
            # delta against what happened to be in the env.
            #
            # This used to install only markdownify + pydantic + reportlab, on the
            # reasoning that "the env already carries 13 of its 14 pyproject deps".
            # That was true of the ZGX Nano, whose zgx env had been populated by its
            # factory image and the other demos -- and false of every fresh machine,
            # because install.py Phase 2 builds that env from demos/requirements.txt,
            # which is four packages (fastapi, uvicorn, httpx, huggingface_hub).
            #
            # The result on a clean box was a demo that installed "successfully" and
            # then died on launch with ModuleNotFoundError: No module named
            # 'sse_starlette'. pip skips what is already satisfied, so listing
            # everything costs nothing on a machine that already has them.
            {"label": "Installing Grant Machine deps into zgx env (full runtime set)",
             "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 "
                    "'beautifulsoup4>=4.15.0' 'fastapi>=0.141.1' 'httpx>=0.28.1' 'jsonschema>=4.26.0' "
                    "'markdownify>=1.2.3' 'openai>=2.29.0' 'psutil>=7.2.2' 'pydantic>=2.13.5' "
                    "'pypdf>=6.19.0' 'reportlab>=4.0' 'python-multipart>=0.0.32' 'pyyaml>=6.0.3' "
                    "'rank-bm25>=0.2.2' 'sse-starlette>=3.4.11' 'uvicorn[standard]>=0.53.0'"},
            {"label": "Verifying Grant Machine imports",
             "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import fastapi, uvicorn, httpx, openai, pydantic, pypdf, rank_bm25, sse_starlette, markdownify, bs4, jsonschema, psutil, yaml, reportlab; print(\"grant imports OK — openai\", openai.__version__, \"| pydantic\", pydantic.VERSION, \"| reportlab\", reportlab.Version)'"},
            # Optional, and deliberately best-effort: SearXNG powers Discover's general
            # web search. Without it search_web reports itself unavailable and the
            # federal catalogue search — which needs no provider — carries the run, so
            # a failure here must not fail the install. Bound to loopback; no API key,
            # no account, nothing routed through a commercial search provider. It is a
            # long-lived side service like Ollama, so teardown does not stop it.
            {"label": "Starting SearXNG for web research (optional — Discover works without it)",
             "cmd": "bash {dir}/scripts/start_searxng.sh",
             # Genuinely best-effort: without it search_web reports itself
             # unavailable and the federal catalogue search carries the run.
             # Flagged so the installer does not fail the demo over it.
             "optional": True},
            {"label": "Verifying Ollama endpoint contract (tool calls, streaming, thinking — E1-E12)",
             "cmd": "cd {dir} && GM_LLM__THINKING_CONTROL=reasoning_effort $HOME/miniforge3/envs/zgx/bin/python3 scripts/endpoint_check.py --base-url http://127.0.0.1:11434/v1 --model qwen3.6:35b --reps 1 --label nano-ollama-install"},
        ],
        "launch_cmd": "bash $HOME/demos/grant-machine/start_demo_8095.sh",
        "port": 8095,
        # Calls the internet at runtime (live grants.gov search, optional SearXNG
        # web research), so its launcher card must never carry an Air-Gap tag.
        "network": "online",
        "port_path": "/",
        # /api/health returns status:"ok" as soon as the process is up, with a
        # separate llm:"ok"|"unreachable" field — "app up, model cold" must not read
        # as a failed launch, and the launcher treating any 200 as live is correct here.
        "health_url": "http://localhost:8095/api/health",
        "log_file": "grant_machine_demo.log",
        # port_kill, not process_pattern: unlike vision/pipeline/spectrum there is no
        # load race to lose — uvicorn binds :8095 in about a second (it builds a BM25
        # index over a 196KB vault at startup and never loads a model; the LLM is
        # contacted lazily, per run). And `-m app.main` is far too generic a pgrep
        # pattern to kill by name safely on a shared box.
        "teardown_strategy": {"type": "port_kill"},
        "discovery": {"type": "port_probe"},
        "readiness_check": {
            "files": [
                "~/demos/grant-machine/app/main.py",
                "~/demos/grant-machine/web/index.html",
                "~/demos/grant-machine/start_demo_8095.sh",
                "~/demos/grant-machine/data/vault",
                "~/demos/grant-machine/data/solicitation",
                # Discover default-denies against this allowlist: without it no search
                # term can leave the device and the mode is inert.
                "~/demos/grant-machine/data/vocabulary/taxonomy.json",
            ],
            "ollama_model": "qwen3.6:35b",
            "path": "~/demos/grant-machine",
        },
    },
    "vehicle": {
        "name": "Port-of-Entry Vehicle Inspection",
        "dir": "automotive-vehicle-inspection",
        # Thin client over host Ollama, the ballistics shape. Upstream ran vLLM
        # in an nvcr.io container against an FP8 checkpoint and published :8095;
        # that image is NVIDIA-only, a second vLLM cannot share the GB10 with
        # Maritime's, and 8095 is Grant Machine. No GPU in the container, so no
        # profile overrides and no `requires`: it runs on every profile.
        "steps": [
            {"label": "Pulling vision model (~15GB — mistral-small3.2, 24B)", "cmd": "ollama pull mistral-small3.2"},
            # Registers mistral-small3.2 with an 8k context as `vehicle-inspector`.
            # Ollama otherwise allocates the model's full 131k context: 36.9 GB
            # resident on the GB10 against 15.8 GB for this. Idempotent, and cd
            # {dir} so the Modelfile resolves -- same pattern as pharmacy/pii.
            {"label": "Registering Ollama model (vehicle-inspector, 8k context)",
             "cmd": "ollama list | grep -q '^vehicle-inspector' || (cd {dir} && ollama create vehicle-inspector -f Modelfile.vehicle)"},
            {"label": "Building Docker container", "cmd": "cd {dir} && docker compose build"},
        ],
        "launch_cmd": "cd {dir} && bash ./start.sh -d",
        # 8097: next free slot after SearXNG (8096). One port only -- inference
        # is host Ollama on 11434, so there are no extra_ports to free.
        "port": 8097,
        "port_path": "/",
        "health_url": "http://localhost:8097/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["vehicle-inspection"]},
        "readiness_check": {
            "files": [
                "~/demos/automotive-vehicle-inspection/backend/main.py",
                "~/demos/automotive-vehicle-inspection/frontend/index.html",
            ],
            "ollama_model": "vehicle-inspector",
            "path": "~/demos/automotive-vehicle-inspection",
        },
    },
    "wildfire": {
        "name": "Wildfire History Atlas",
        "dir": "wildfire-atlas",
        # Thin client over host Ollama, the vehicle shape. DuckDB runs on the
        # Grace CPU inside a python:3.12-slim container -- no GPU in the
        # container, so no profile overrides and no `requires`.
        "steps": [
            # Shared with Grant Machine and PII. Guarded, the way PII's step is:
            # a bare `ollama pull` on a box that already has the tag can swap
            # the build under the demos sharing it (pii README, "pull" warning).
            {"label": "Pulling analyst model (~22GB — qwen3.6:35b)",
             "cmd": "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"},
            # 8k-context registration (Modelfile.fire); same pattern as vehicle-inspector.
            {"label": "Registering Ollama model (fire-analyst, 8k context)",
             "cmd": "ollama list | grep -q '^fire-analyst' || (cd {dir} && ollama create fire-analyst -f Modelfile.fire)"},
            # Before the data steps: the dataset build runs inside this image.
            {"label": "Building Docker container", "cmd": "cd {dir} && docker compose build"},
            {"label": "Map glyphs and sprites", "cmd": "cd {dir} && bash scripts/fetch_data.sh assets"},
            {"label": "Fire record (FPA-FOD 1992–2020, ~224MB → fires.parquet)",
             "cmd": "cd {dir} && bash scripts/fetch_data.sh fires",
             "heartbeat": {"label": "fire record", "path": "{dir}/data/raw", "total_gb": 1.2}},
            {"label": "Offline US basemap (Protomaps extract, ~1-3GB)",
             "cmd": "cd {dir} && bash scripts/fetch_data.sh basemap",
             "heartbeat": {"label": "basemap", "path": "{dir}/data/tiles", "total_gb": 2.5}},
        ],
        "launch_cmd": "cd {dir} && bash ./start.sh -d",
        # 8098: next free slot after vehicle (8097). One port only -- inference
        # is host Ollama on 11434, so there are no extra_ports to free.
        "port": 8098,
        "port_path": "/",
        "health_url": "http://localhost:8098/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["wildfire-atlas"]},
        "readiness_check": {
            "files": [
                "~/demos/wildfire-atlas/backend/main.py",
                "~/demos/wildfire-atlas/frontend/index.html",
                "~/demos/wildfire-atlas/data/fires.parquet",
                "~/demos/wildfire-atlas/data/tiles/basemap.pmtiles",
            ],
            "ollama_model": "fire-analyst",
            "path": "~/demos/wildfire-atlas",
        },
    },

    "metro311": {
        "name": "Louisville 311 Service Desk",
        "dir": "louisville-311",
        # Ported from wildfire (same thin-client shape): DuckDB on the CPU in a
        # python:3.12-slim container, host Ollama for the model. No GPU in the
        # container, so no profile overrides and no `requires`.
        "steps": [
            # Guarded, unlike a bare pull: an `ollama pull` on a box that already
            # has the tag can swap the build under PII and Grant Machine, which
            # share this copy (pii-demo-containerized-docker/README.md).
            {"label": "Pulling analyst model (~22GB — qwen3.6:35b, shared with PII and Grant)",
             "cmd": "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"},
            # Before the data steps: the fetch and the dataset build run inside this image.
            {"label": "Building Docker container", "cmd": "cd {dir} && docker compose build"},
            {"label": "Map glyphs and sprites", "cmd": "cd {dir} && bash scripts/fetch_data.sh assets"},
            # 18 yearly layers, 2.4M rows: 2.5-4 min to fetch (the server varies), ~1 min to build (2026-11-13).
            {"label": "Louisville 311 requests 2010–2026 (18 ArcGIS layers → requests.parquet, ~5 min)",
             "cmd": "cd {dir} && bash scripts/fetch_data.sh requests",
             "heartbeat": {"label": "311 records", "path": "{dir}/data/raw", "total_gb": 0.13}},
            {"label": "Offline Louisville basemap (Protomaps extract, street detail)",
             "cmd": "cd {dir} && bash scripts/fetch_data.sh basemap",
             "heartbeat": {"label": "basemap", "path": "{dir}/data/tiles", "total_gb": 0.035}},
        ],
        "launch_cmd": "cd {dir} && bash ./start.sh -d",
        # 8100: 8099 was taken by Mission Continues (since retired; 8099 is free).
        # One port only -- inference
        # is host Ollama on 11434, so there are no extra_ports to free.
        "port": 8100,
        "port_path": "/",
        "health_url": "http://localhost:8100/api/health",
        "teardown_strategy": {"type": "docker_compose"},
        "discovery": {"type": "docker_container", "patterns": ["louisville-311"]},
        "readiness_check": {
            "files": [
                "~/demos/louisville-311/backend/main.py",
                "~/demos/louisville-311/frontend/index.html",
                "~/demos/louisville-311/data/requests.parquet",
                "~/demos/louisville-311/data/tiles/basemap.pmtiles",
            ],
            "ollama_model": "qwen3.6:35b",
            "path": "~/demos/louisville-311",
        },
    },
    "fraud": {
        "name": "Fraud Sentinel — Private Pattern Detection",
        "dir": "fraud-sentinel",
        # Native FastAPI + SSE over host Ollama, like Grant Machine / Pipeline / Vision.
        # Detects fraud pattern clusters (velocity, MCC deviation, amount banding,
        # unsupervised anomaly, entity links) and exposes them through an AI
        # triage interface with a gated privacy toggle. Synthetic data, labelled.
        "steps": [
            {"label": "Installing Fraud Sentinel deps into zgx env (fastapi, uvicorn, httpx, openai, pydantic, pypdf, rank-bm25, sse-starlette, jsonschema, psutil, pyyaml, python-multipart, reportlab, markdownify, beautifulsoup4)",
             "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -m pip install --timeout 60 --retries 10 'fastapi>=0.141.1' 'uvicorn[standard]>=0.53.0' 'httpx>=0.28.1' 'openai>=2.29.0' 'pydantic>=2.13.5' 'pypdf>=6.19.0' 'rank-bm25>=0.2.2' 'sse-starlette>=3.4.11' 'jsonschema>=4.26.0' 'psutil>=7.2.2' 'pyyaml>=6.0.3' 'python-multipart>=0.0.32' 'reportlab>=4.0' 'markdownify>=1.2.3' 'beautifulsoup4>=4.15.0'"},
            {"label": "Verifying Fraud Sentinel imports",
             "cmd": "$HOME/miniforge3/envs/zgx/bin/python3 -c 'import fastapi, uvicorn, httpx, openai, pydantic, pypdf, rank_bm25, sse_starlette, jsonschema, psutil, yaml, reportlab, markdownify, bs4; print(\\\"fraud imports OK\\\")'"},
            # The checker is Grant Machine's (it imports grant-machine's app package), so it
            # runs from that dir; it verifies the same host Ollama + qwen3.6:35b contract
            # Fraud Sentinel uses. Its report lands in grant-machine/reports/ (gitignored).
            {"label": "Verifying Ollama endpoint contract (tool calls, streaming, thinking — E1-E12)",
             "cmd": "cd $HOME/demos/grant-machine && GM_LLM__THINKING_CONTROL=reasoning_effort $HOME/miniforge3/envs/zgx/bin/python3 scripts/endpoint_check.py --base-url http://127.0.0.1:11434/v1 --model qwen3.6:35b --reps 1 --label fraud-install"},
        ],
        "launch_cmd": "bash $HOME/demos/fraud-sentinel/start_demo_8091.sh",
        "port": 8091,
        "port_path": "/",
        "health_url": "http://localhost:8091/api/health",
        "log_file": "fraud_sentinel_demo.log",
        "teardown_strategy": {"type": "port_kill"},
        "discovery": {"type": "port_probe"},
        "readiness_check": {
            "files": [
                "~/demos/fraud-sentinel/app/main.py",
                "~/demos/fraud-sentinel/web/index.html",
                "~/demos/fraud-sentinel/start_demo_8091.sh",
                "~/demos/fraud-sentinel/data/vault",
            ],
            "ollama_model": "qwen3.6:35b",
            "path": "~/demos/fraud-sentinel",
        },
    },
}
