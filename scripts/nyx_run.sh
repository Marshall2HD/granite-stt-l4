#!/usr/bin/env bash
# Submit a serialized, lock-guarded detached job to nyx gpu-work/gpu-work-l4
# using the exact /workspace/.gpu.lock and /workspace/.gpu-runs/<id> protocol.
set -euo pipefail
KUBECONFIG=${KUBECONFIG:-/Volumes/Mimi/Developer/internal/public/home-ops/kubeconfig}
export KUBECONFIG

ID="${1:?usage: nyx_run.sh <job_id> <gb> <for_secs> <what> <cmd>}"
GB="${2:?}"
FOR_S="${3:?}"
WHAT="${4:?}"
CMD="${5:?}"
TIMEOUT_S=$((FOR_S + 300))
NEED_MIB=$(python3 -c "import math; print(math.ceil(($GB + 1.0) * 1024))")
XLA_FRAC=$(python3 -c "print(f'{min(0.80, $GB / 22.5):.3f}')")

kubectl -n gpu-work exec -i deploy/gpu-work-l4 -- sh -s << REMOTE
set -eu
RUNS="/workspace/.gpu-runs"
LOCK="/workspace/.gpu.lock"
PY_DIR="/workspace/.gpu-python"
RUNDIR="\$RUNS/$ID"
mkdir -p "\$RUNS" "\$PY_DIR"

if ! flock -n "\$LOCK" true 2>/dev/null; then
  holder=\$(cat "\$RUNS/current/meta.json" 2>/dev/null || true)
  echo "nyx GPU lock (\$LOCK) is held\${holder:+: \$holder}" >&2
  exit 3
fi

mem_line=\$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' \r')
used_mib=\$(printf '%s' "\$mem_line" | cut -d, -f1 | cut -d. -f1)
total_mib=\$(printf '%s' "\$mem_line" | cut -d, -f2 | cut -d. -f1)
free_mib=\$(( \${total_mib:-0} - \${used_mib:-0} ))
if [ "\$free_mib" -lt $NEED_MIB ]; then
  echo "nyx L4 only has \$((free_mib / 1024)) GiB free (\$used_mib/\$total_mib MiB used)" >&2
  exit 3
fi

mkdir -p "\$RUNDIR"
cat > "\$RUNDIR/cmd.sh" <<'__CMD_EOF__'
$CMD
__CMD_EOF__
chmod 700 "\$RUNDIR/cmd.sh"

ts=\$(date +%s)
until=\$((ts + $FOR_S))
boot_id=\$(cat /proc/sys/kernel/random/boot_id 2>/dev/null | tr -d '\n' || true)
cat > "\$RUNDIR/meta.json" <<META
{"id":"$ID","who":"granite-stt-l4","what":"$WHAT","gb":$GB,"thread":"74745214","for_s":$FOR_S,"started_at":\$ts,"until":\$until,"boot_id":"\$boot_id"}
META

cat > "\$RUNDIR/wrap.sh" <<'__WRAP_EOF__'
#!/bin/sh
RUNDIR="\$1" LOCK="\$2" RUNS="\$3" TIMEOUT_S="\$4" LEASE_ID="\$5" LEASE_GB="\$6" PY_DIR="\$7" XLA_FRAC="\$8"
exec 9>"\$LOCK"
if ! flock -n 9; then
  ts=\$(date +%s)
  printf '{"exit":75,"ended_at":%s,"reason":"lock_busy"}\n' "\$ts" > "\$RUNDIR/exit.json"
  exit 75
fi
echo \$\$ > "\$RUNDIR/wrapper.pid"
ln -sfn "\$RUNDIR" "\$RUNS/current"
: > "\$RUNDIR/output.log"
: > "\$RUNDIR/started"
export GPU_LEASE_ID="\$LEASE_ID"
export GPU_QUEUE_GB="\$LEASE_GB"
export PYTHONPATH="\${PY_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="\$XLA_FRAC"
setsid timeout --signal=TERM --kill-after=30 "\$TIMEOUT_S" sh "\$RUNDIR/cmd.sh" >> "\$RUNDIR/output.log" 2>&1 </dev/null &
child=\$!
echo "\$child" > "\$RUNDIR/child.pid"
set +e
wait "\$child"
rc=\$?
ts=\$(date +%s)
printf '{"exit":%s,"ended_at":%s}\n' "\$rc" "\$ts" > "\$RUNDIR/exit.json"
[ "\$(readlink "\$RUNS/current" 2>/dev/null || true)" = "\$RUNDIR" ] && rm -f "\$RUNS/current"
exit "\$rc"
__WRAP_EOF__
chmod 700 "\$RUNDIR/wrap.sh"

setsid "\$RUNDIR/wrap.sh" "\$RUNDIR" "\$LOCK" "\$RUNS" "$TIMEOUT_S" "$ID" "$GB" "\$PY_DIR" "$XLA_FRAC" </dev/null >/dev/null 2>&1 &
for i in \$(seq 1 20); do
  if [ -f "\$RUNDIR/started" ] || [ -f "\$RUNDIR/exit.json" ]; then break; fi
  sleep 0.2
done
echo "STARTED $ID in \$RUNDIR"
REMOTE
