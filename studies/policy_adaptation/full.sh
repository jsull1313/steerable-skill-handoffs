#!/usr/bin/env bash
# Run one source–seed pair at a time and retain its completed observation bank as gzip.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:-outputs/policy-adaptation}"
for source in right90 ramp specialist; do
    for seed in 0 1 2; do
        uv run --locked --extra successors python -u -m studies.policy_adaptation.run \
            --profile full --sources "$source" --seeds "$seed" --out "$out"
        trial="$out/full/$source/s$seed"
        obs="$trial/bc/cache/obs.npy"
        if [[ -f "$trial/result.json" && -f "$obs" ]]; then
            gzip -3 --stdout "$obs" > "$obs.gz.partial"
            gzip --test "$obs.gz.partial"
            mv "$obs.gz.partial" "$obs.gz"
            rm "$obs"
        fi
    done
done
