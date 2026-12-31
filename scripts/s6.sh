#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${S6_ROOT:?Set S6_ROOT to an absolute working directory first}"
[[ "$S6_ROOT" = /* ]] || { echo "Need an absolute S6_ROOT" >&2; exit 2; }
sd="${S6_SD:-$S6_ROOT/models/sd35}"
teacher="${S6_DAV:-$S6_ROOT/models/dav2}"
raw="${S6_RAW:-$S6_ROOT/raw/cc12m}"
mat="${S6_NYU:-$S6_ROOT/nyu_depth_v2_labeled.mat}"
data="$S6_ROOT/pack"
out="$S6_ROOT/runs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$out" "$S6_ROOT/reports"
runner=(torchrun --standalone --nproc-per-node=4)
base=(--data "$data" --sd "$sd" --teacher "$teacher")
train() {
    local arm="$1" until="$2"
    local opts=()
    if [[ -f "$out/S6-$arm/latest.json" ]]; then
        local prev
        prev=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["step"])' "$out/S6-$arm/latest.json")
        if ((prev >= until)); then echo "Already at $prev, skipping $arm until $until"; return; fi
        opts+=(--resume)
    fi
    "${runner[@]}" -m s6.train "${base[@]}" --out "$out" --arm "$arm" --until "$until" --micro "${S6_MICRO:-4}" --workers "${S6_WORKERS:-6}" "${opts[@]}" 2>&1 | tee -a "$out/$arm.log"
}
report() {
    local code="$1"
    python -m s6.report --a "$out/S6-A/eval/$code" --b "$out/S6-B/eval/$code" --out "$S6_ROOT/reports/$code"
}
case "${1:-}" in
    models) python -m s6.download models --root "$S6_ROOT/models" ;;
    download) python -m s6.download cc12m --root "$S6_ROOT/raw" ;;
    prepare)
        python -m s6.prepare --raw "$raw" --nyu "$mat" --out "$data"
        python -m s6.cache --data "$data" --sd "$sd" ;;
    smoke) "${runner[@]}" -m tests.gpu_smoke ;;
    train) train "${2:?A or B}" "${3:-46875}" ;;
    pilot)
        train A 5000
        train B 5000
        report val_5000_4 ;;
    full)
        train A 46875
        train B 46875
        report val_46875_4 ;;
    test)
        for arm in A B; do
            for split in test nyu; do
                "${runner[@]}" -m s6.evaluate "${base[@]}" --weights "$out/S6-$arm/ema_46875.pt" --out "$out/S6-$arm/eval" --split "$split"
            done
        done
        report test_46875_4
        report nyu_46875_4 ;;
    report) report "${2:?e.g. val_5000_4}" ;;
    *) echo "Usage: bash scripts/s6.sh {models|download|prepare|smoke|train A|pilot|full|test|report val_5000_4}" >&2; exit 2 ;;
esac
