#!/usr/bin/env bash
# repro_30760/run_repro.sh
# ========================
# End-to-end reproducer for sglang issue #30760 (HiCache TP all_reduce
# deadlock under per-rank divergence).
#
# This script needs ZERO changes to sglang source. It injects the divergence
# via repro_30760/usercustomize.py, which Python auto-imports from PYTHONPATH
# inside every spawned TP worker.
#
# Usage:
#   bash repro_30760/run_repro.sh <MODEL_PATH> [MODE]
#     MODE = "broken" (default) -> expect DEADLOCKED  (reproduces the bug)
#            "fixed"             -> expect ALL SUCCEEDED (bug fixed in source)
#
# Env overrides:
#   REPRO_PORT        (default 30000)
#   REPRO_TP          (default 4)
#   REPRO_N_REQ       (default 12)
#   REPRO_CLIENT_TO   (default 120)
#   REPRO_HEALTH_TO   (default 900)  seconds to wait for server ready
#   SGLANG_REPRO_30760_AFTER  (default 3) get_num_allocatable_reqs call on
#                                       rank 0 after which the per-rank
#                                       divergence starts.
#
set -u

MODEL_PATH="${1:?usage: bash repro_30760/run_repro.sh <MODEL_PATH> [broken|fixed]}"
MODE="${2:-broken}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${REPRO_PORT:-30000}"
TP="${REPRO_TP:-4}"
N_REQ="${REPRO_N_REQ:-12}"
CLIENT_TO="${REPRO_CLIENT_TO:-120}"
HEALTH_TO="${REPRO_HEALTH_TO:-900}"
# Use the idle GPUs (4-7) by default; override if your free GPUs differ.
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

export PYTHONPATH="$HERE:${PYTHONPATH:-}"
export SGLANG_REPRO_30760="${SGLANG_REPRO_30760:-1}"
export CUDA_VISIBLE_DEVICES
LOG_DIR="$HERE/evidence_${MODE}"
mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server.log"
CLIENT_LOG="$LOG_DIR/client.log"
STACK_LOG="$LOG_DIR/deadlock_stacks.log"

echo "============================================================"
echo " issue #30760 reproducer  (MODE=$MODE)"
echo " model=$MODEL_PATH  tp=$TP  port=$PORT  n_req=$N_REQ"
echo " injector=SGLANG_REPRO_30760=$SGLANG_REPRO_30760"
echo " PYTHONPATH=$PYTHONPATH"
echo " logs -> $LOG_DIR"
echo "============================================================"

# 1) launch server in background
echo "[run] launching server..."
python "$HERE/reproduce.py" "$MODEL_PATH" \
    --tp-size "$TP" \
    --port "$PORT" \
    --enable-hierarchical-cache \
    --hicache-ratio 0.1 \
    --hicache-write-policy write_through \
    --hicache-storage-backend file \
    --host 127.0.0.1 \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[run] server pid=$SERVER_PID"

cleanup() {
    echo "[run] cleanup: killing server pid=$SERVER_PID and children"
    pkill -P "$SERVER_PID" 2>/dev/null
    kill -9 "$SERVER_PID" 2>/dev/null
    # also nuke any lingering sglang scheduler workers
    pkill -9 -f "reproduce.py" 2>/dev/null
}
trap cleanup EXIT

# 2) wait for /health
echo "[run] waiting for /health (timeout ${HEALTH_TO}s)..."
READY=0
for ((i=0; i<HEALTH_TO; i++)); do
    if curl -s -o /dev/null -m 2 "http://127.0.0.1:${PORT}/health"; then
        READY=1
        echo "[run] server ready after ~${i}s"
        break
    fi
    # if server process died, stop early
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run] server process died before becoming ready!"
        break
    fi
    sleep 1
done

if [[ "$READY" -ne 1 ]]; then
    echo "[run] server did not become ready. tail of server.log:"
    tail -n 40 "$SERVER_LOG"
    exit 2
fi

# give it a moment to finish warmup
sleep 5

# 3) run client (this is what triggers the divergence at update_running_batch)
echo "[run] running client burst (n=$N_REQ, timeout=${CLIENT_TO}s)..."
python "$HERE/client.py" --port "$PORT" --n "$N_REQ" --timeout "$CLIENT_TO" \
    > "$CLIENT_LOG" 2>&1
cat "$CLIENT_LOG"

# 4) decide deadlock: re-check /health; a deadlocked server stops responding
echo "[run] re-checking /health after client burst..."
HEALTH_AFTER=0
for ((i=0; i<10; i++)); do
    if curl -s -o /dev/null -m 3 "http://127.0.0.1:${PORT}/health"; then
        HEALTH_AFTER=1
        break
    fi
    sleep 2
done

DEADLOCKED=0
if [[ "$HEALTH_AFTER" -ne 1 ]]; then
    DEADLOCKED=1
    echo "[run] /health is UNRESPONSIVE -> server is deadlocked."
fi
# also honor client's own verdict
if grep -q "DEADLOCKED" "$CLIENT_LOG"; then
    DEADLOCKED=1
fi

# 5) on deadlock, capture py-spy stacks of all sglang workers
if [[ "$DEADLOCKED" -eq 1 ]]; then
    echo "[run] capturing py-spy stacks of all sglang processes -> $STACK_LOG"
    : > "$STACK_LOG"
    # Match both the parent (reproduce.py) and spawned TP scheduler workers,
    # which rename themselves to "sglang::scheduler_TPn" via setproctitle.
    PIDS=$(pgrep -f "reproduce.py|sglang::scheduler" | sort -u)
    if [[ -z "$PIDS" ]]; then
        echo "(no sglang processes found by pgrep)" >> "$STACK_LOG"
    fi
    for pid in $PIDS; do
        {
            echo ""
            echo "===================================================="
            echo "----- py-spy dump pid=$pid -----"
            ps -o pid,cmd -p "$pid" 2>/dev/null | tail -n +2
            echo "----------------------------------------------------"
        } >> "$STACK_LOG"
        py-spy dump --pid "$pid" >> "$STACK_LOG" 2>&1 || \
            echo "(py-spy failed for $pid)" >> "$STACK_LOG"
    done
    echo "[run] stacks saved. grep for 'check_prefetch_progress' / '_all_reduce_attn_groups' / 'broadcast_pyobj'."
fi

# 6) final verdict vs expectation
echo "============================================================"
if [[ "$MODE" == "broken" ]]; then
    if [[ "$DEADLOCKED" -eq 1 ]]; then
        echo "PASS (reproduced): MODE=broken and server DEADLOCKED as expected."
        echo "     Issue #30760 is present. See $STACK_LOG for the stack."
        RC=0
    else
        echo "FAIL: MODE=broken but server did NOT deadlock (could not reproduce)."
        RC=1
    fi
else # fixed
    if [[ "$DEADLOCKED" -eq 0 ]]; then
        echo "PASS (fixed verified): MODE=fixed and server ALIVE (all requests served)."
        RC=0
    else
        echo "FAIL: MODE=fixed but server still DEADLOCKED (fix did not work)."
        RC=1
    fi
fi
echo "============================================================"

exit $RC
