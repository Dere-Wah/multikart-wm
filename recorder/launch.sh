#!/usr/bin/env bash
# Run a block of races on several collectors at once, each on its own contiguous seed range.
#
#   recorder/launch.sh OUT FIRST_SEED RACES COLLECTORS [recorder.record options...]
#
# Collector i logs to OUT/logs/collect_<i>.log: one JSON line per race (or per failed race), with
# the emulator's own output around them. Races already in OUT are skipped, so the same command
# resumes a stopped run. Returns when every collector has exited. A race with views uses about 4
# cores on average (one for the true race, then 8 replays at once), a state-only race one.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 first=$2 races=$3 n=$4
shift 4
mkdir -p "$out/logs"
export SDL_ASSERT=always_ignore
py=$(uv run python -c 'import sys; print(sys.executable)')
per=$(((races + n - 1) / n))
pids=()
for ((i = 0; i < n; i++)); do
  start=$((first + i * per))
  count=$((first + races - start < per ? first + races - start : per))
  ((count > 0)) || break
  "$py" -m recorder.record --out "$out" --seed "$start" --races "$count" "$@" >>"$out/logs/collect_$i.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
