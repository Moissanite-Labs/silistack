#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python_bin="${PYTHON:-python3}"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum --quiet -c SHA256SUMS
for mode in default optimized strict; do
    case "$mode" in
        default) flags=(-I -B) ;;
        optimized) flags=(-I -O -B) ;;
        strict) flags=(-I -B -W error) ;;
    esac
    mkdir "$scratch/$mode"
    git ls-files -z | tar --null -T - -cf - | tar -C "$scratch/$mode" -xf -
    (
        cd "$scratch/$mode"
        sha256sum --quiet -c SHA256SUMS
        "$python_bin" "${flags[@]}" audit.py
        "$python_bin" "${flags[@]}" native/audit.py
    ) > "$scratch/$mode.log" 2>&1 || { cat "$scratch/$mode.log"; exit 1; }
    cmp "$scratch/default.log" "$scratch/$mode.log"
done
cat "$scratch/default.log"
sha256sum < "$scratch/default.log"
printf '%s\n' 'Three isolated audits produced byte-identical output.'
