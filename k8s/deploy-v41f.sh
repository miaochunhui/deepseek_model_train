#!/usr/bin/env bash
# Create the ConfigMap with recipe/scripts/data and submit the V4.1f 100M Job.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KUBECTL="${KUBECTL:-kubectl}"
cd "$REPO_ROOT"
"$KUBECTL" create configmap deepseek-v41f-files -n gpu-batch \
  --from-file=c4_v41_gpu.py=recipes/c4_v41_gpu.py \
  --from-file=__init__.py=recipes/__init__.py \
  --from-file=run_train_v41_8gpu.sh=scripts/run_train_v41_8gpu.sh \
  --from-file=bootstrap_env.sh=scripts/bootstrap_env.sh \
  --from-file=patch_v41_cuda_runtime.py=scripts/patch_v41_cuda_runtime.py \
  --from-file=c4_test_data.json=data/c4_test/data.json \
  --from-file=tokenizer.json=assets/deepseek_v3/tokenizer.json \
  --from-file=tokenizer_config.json=assets/deepseek_v3/tokenizer_config.json \
  --dry-run=client -o yaml | "$KUBECTL" apply -f -
"$KUBECTL" apply -f k8s/job-v41f-8gpu-1min.yaml
