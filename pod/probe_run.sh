#!/bin/bash
# Hook checks, then extraction only if they pass. Output in /root/probe_out.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
python -m probe.extract checks --model /root/dory --attempts data/probe/attempts.jsonl.gz --out /root/probe_out
status=$?
echo "CHECKS_EXIT $status"
if [ $status -ne 0 ]; then echo CHECKS_FAILED; exit 1; fi
python -m probe.extract extract --model /root/dory --attempts data/probe/attempts.jsonl.gz --out /root/probe_out
echo "EXTRACT_EXIT $?"
echo RUN_DONE
