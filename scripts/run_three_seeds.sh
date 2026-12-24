#!/usr/bin/env bash
# Run sequentially on one visible GPU. The previous positional MOSI interface is supported.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=mosi
case "${1:-}" in
    mosi|mosei|lmvd) dataset="$1"; shift ;;
esac
if (( $# > 3 )); then
    echo "Usage: $0 [mosi|mosei|lmvd] [data-dir] [output-dir] [config]" >&2
    exit 2
fi
default_data="data/$dataset"
if [[ "$dataset" == "mosi" ]]; then default_data=data; fi
data="${1:-$default_data}"
output="${2:-outputs/$dataset}"
config="${3:-$dataset}"
python="${PYTHON:-python}"
rules=(Acc2 Acc7 MAE)
if [[ "$dataset" == "lmvd" ]]; then rules=(avg accuracy precision recall f1); fi
for seed in 42 1111 2024; do
    run="$output/seed$seed"
    common=(--dataset "$dataset" --config "$config" --seed "$seed" --data-dir "$data")
    "$python" -m cop_mamba train "${common[@]}" --output "$run"
    for rule in "${rules[@]}"; do
        "$python" -m cop_mamba evaluate "${common[@]}" \
            --checkpoint "$run/best_$rule.pt" --output "$run/test_$rule"
    done
done
"$python" scripts/summarize.py "$output" --dataset "$dataset"
