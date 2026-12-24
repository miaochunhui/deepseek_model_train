#!/usr/bin/env bash
# Create the recipe/script ConfigMap and submit the 8-GPU 1-minute Job.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KUBECTL="${KUBECTL:-kubectl}"
cd "$REPO_ROOT"
"$KUBECTL" create configmap deepseek-train-files -n gpu-batch \
  --from-file=c4_v4_gpu.py=recipes/c4_v4_gpu.py \
  --from-file=run_train_2gpu.sh=scripts/run_train_2gpu.sh \
  --from-file=run_train_8gpu.sh=scripts/run_train_8gpu.sh \
  --from-file=bootstrap_env.sh=scripts/bootstrap_env.sh \
  --dry-run=client -o yaml | "$KUBECTL" apply -f -
"$KUBECTL" apply -f k8s/job-8gpu-1min.yaml
