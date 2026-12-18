#!/bin/bash
# Run first on a fresh pod. Installs a runpodctl new enough to work with the
# pod-scoped key, confirms it can read this pod, then starts the delete timer.
# Usage: setup_timer.sh <minutes>
set -euo pipefail
MINUTES=${1:?minutes until the pod deletes itself}
set -a; . /etc/rp_environment; set +a
curl -sfL -o /usr/local/bin/runpodctl https://github.com/runpod/runpodctl/releases/download/v3.2.0/runpodctl-linux-amd64
chmod 755 /usr/local/bin/runpodctl
/usr/local/bin/runpodctl version
/usr/local/bin/runpodctl pod get "$RUNPOD_POD_ID" > /root/pod_self.json
echo "runpodctl can read pod $RUNPOD_POD_ID: $(grep -o '"runtimeStatus": *"[a-z]*"' /root/pod_self.json)"
nohup setsid bash -c "sleep ${MINUTES}m; echo fired \$(date -u); /usr/local/bin/runpodctl pod delete \"\$RUNPOD_POD_ID\"" > /root/delete_timer.log 2>&1 < /dev/null &
echo "delete timer started $(date -u +%FT%TZ), fires $(date -u -d "+${MINUTES} minutes" +%FT%TZ)" | tee /root/delete_timer_started.txt
