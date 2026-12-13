#!/usr/bin/env bash
# Runs training and scoring on a Colab runtime reached over SSH (colab ssh). Run it inside tmux so that it keeps going
# when the SSH connection drops. Resumable: run it again after any interruption.
#   bash colab_remote_run.sh                 core + search + score
#   bash colab_remote_run.sh search          one stage only (core, search or score)
# Expects Google Drive mounted at /content/drive (colab drivemount) and the project at $PROJ.
set -euo pipefail
PROJ="${PROJ:-/content/drive/MyDrive/runhai/papers/InceptionV3-Based Blood Cell Classification for Cancer Detection}"
LOCAL_CACHE=/content/cache
STAGES="${*:-core search score}"

[[ -f "$PROJ/run_all.sh" ]] || { echo "project not found at $PROJ (is Google Drive mounted? run 'colab drivemount' first)"; exit 1; }
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| bf16:', torch.cuda.is_bf16_supported())"

# memory-mapped reads from Google Drive are slow: copy the image caches to the runtime's own disk and verify them
mkdir -p "$LOCAL_CACHE"
rsync -ah --info=progress2 "$PROJ/cache/" "$LOCAL_CACHE/"
python3 - "$PROJ" "$LOCAL_CACHE" <<'EOF'
import hashlib, json, sys
proj, cache = sys.argv[1], sys.argv[2]
for name, sha in json.load(open(f"{proj}/results/data_summary.json"))["cache_sha256"].items():
    h = hashlib.sha256()
    with open(f"{cache}/{name}.npy", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    assert h.hexdigest() == sha, f"{name}: checksum differs from data_summary.json; upload the cache folder again"
    print("cache ok:", name)
EOF

cd "$PROJ"
for st in $STAGES; do
  CACHE_DIR="$LOCAL_CACHE" PYTHON=python3 RUN_LOG="$PROJ/run_log_colab.txt" bash run_all.sh "$st"   # stops at the first failing stage
done
echo "all requested stages done; when 'score' has finished, sync results/ to the Mac and run './run_all.sh report' there"
