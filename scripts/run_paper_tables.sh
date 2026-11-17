#!/usr/bin/env bash
set -euo pipefail

model=${MODEL:-mistral}
length=${CONTEXT_LENGTH:-8192}
python=${PYTHON:-python}

for method in vanilla scsp echo echo_scsp htp htp_scsp; do
  args=(--preset "$model/$length/$method")
  if [[ -n ${MODEL_PATH:-} ]]; then
    args+=(--model-path "$MODEL_PATH")
  fi
  "$python" -m scout_embedding.cli "${args[@]}" "$@"
done
