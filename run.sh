#!/usr/bin/env bash
# Usage: ./run.sh train|test|predict RAW_DIR RUNS_DIR [script options...]
set -euo pipefail
if [ "$#" -lt 3 ]; then echo 'Usage: ./run.sh train|test|predict RAW_DIR RUNS_DIR [options]' >&2; exit 2; fi
case "$1" in train|test|predict) cmd=$1;; *) echo "Unexpected command: $1" >&2; exit 2;; esac
raw=$(cd "$2" && pwd -P)
mkdir -p "$3"
runs=$(cd "$3" && pwd -P)
shift 3
cd "$(dirname "$0")"
# Git does not preserve file write bits. The original GRU loader checks them.
chmod a-w runtime/tmp/dec17_bridgegru/network{2,8}.pt
bindings=()
for d in runtime/mnt/* runtime/tmp/* runtime/dev/shm/*; do
    bindings+=(-v "$PWD/$d:/${d#runtime/}:ro")
done
docker run --rm --network none --gpus all --shm-size 2g --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl "${bindings[@]}" -v "$PWD:/project:ro" \
    -v "$raw:/bars:ro" -v "$runs:/runs" "${FINANCE_IMAGE:-finance-prediction:replay}" \
    "scripts/$cmd.py" --raw /bars "$@"
