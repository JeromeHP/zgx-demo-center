"""Download the GLiNER2 PII detector into this demo's models/ directory.

The single source of truth for which weights the demo uses: download_models.sh
and the launcher's install step both run this file. The agent model itself
(qwen3.6:35b) is an `ollama pull`, not part of this download.
"""
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "fastino/gliner2-privacy-filter-PII-multi"      # Apache-2.0, ~1.2 GB
DEST = Path(__file__).resolve().parent / "models" / "gliner2-pii"

print(f"Downloading {REPO} -> {DEST}", flush=True)
path = snapshot_download(repo_id=REPO, local_dir=str(DEST),
                         allow_patterns=["*.json", "*.safetensors", "encoder_config/*"])
print("DONE ->", path, flush=True)
