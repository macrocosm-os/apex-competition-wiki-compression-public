#!/usr/bin/env bash
# Runs one evaluation the way the platform does: the player and the referee as two containers on
# a private network with no route out, the model mounted read-only at the spec's target_path, and
# the spec's resource limits on both.
#
#   tools/run_local.sh <model.onnx> [round-input.json] [out-dir]
#
# Needs both images built (see README) and a pool under referee/pool/ at referee build time.
set -euo pipefail

MODEL=$(realpath "${1:?usage: tools/run_local.sh <model.onnx> [round-input.json] [out-dir]}")
INPUT=${2:-fixtures/input.json}
OUT=${3:-out}
PLAYER_IMAGE=${PLAYER_IMAGE:-wiki-player}
REFEREE_IMAGE=${REFEREE_IMAGE:-wiki-referee}
RUN=wiki-$$

mkdir -p "$OUT"
OUT=$(realpath "$OUT")
rm -rf "$OUT/result.json" "$OUT/history"
# The referee runs as uid 1000 and writes into this bind mount.
chmod 777 "$OUT"

cleanup() {
  docker logs "$RUN-player" >"$OUT/player.log" 2>&1 || true
  docker rm -f "$RUN-player" >/dev/null 2>&1 || true
  docker network rm "$RUN" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$RUN" >/dev/null
docker run -d --name "$RUN-player" --network "$RUN" --cpus 2 --memory 2g \
  -v "$MODEL:/app/submission.onnx:ro" "$PLAYER_IMAGE" >/dev/null
docker run --rm --name "$RUN-referee" --network "$RUN" --cpus 2 --memory 2g \
  -e MATCH_ID=local -e SEED=0 -e NUM_PLAYERS=1 -e PLAYER_URLS="http://$RUN-player:8000" \
  -e CONFIG_JSON="$(cat "$INPUT")" -v "$OUT:/data" "$REFEREE_IMAGE"

python3 - "$OUT/result.json" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
details = result["metadata"].get("details", {})
print(f"raw_score        {result['raw_scores'][0]:.4f}")
print(f"terminal_reason  {result['terminal_reason']}")
for item in result["metadata"].get("summary", []):
    print(f"{item['key']:16} {item['value']}")
for call in details.get("calls", []):
    print(f"{call['call']:16} {call['status']}  {call['latency_s']} s")
PY
