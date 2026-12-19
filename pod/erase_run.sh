#!/bin/bash
# Erase test on the pod (ERASE_PLAN.md). NOT RUN: needs the user's approval first.
# Usage: erase_run.sh <stage> <budget-hours> [N]
#   stage = checks | pilot | main N | secondary | replay
# Each stage is resumable and stops itself when its wall-time budget is used up. Output in /root/erase_out.
# Run pod/setup_timer.sh first (delete timer at the hard cap), and the hook checks before any generation.
set -uo pipefail
STAGE=${1:?stage}
HOURS=${2:?budget hours for this stage}
. /root/venv/bin/activate
cd /root/loopwatch
MODEL=$(ls -d /root/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)
OUT=/root/erase_out
mkdir -p "$OUT"
G="python -u -m followup.erase.generate --model $MODEL --out $OUT --budget-hours $HOURS --batch 16 --max-new 12000"
case "$STAGE" in
  checks)    python -u -m followup.erase.checks --model "$MODEL" --out "$OUT"; echo "CHECKS_EXIT $?" ;;
  pilot)     [ -f "$OUT/checks.json" ] && grep -q '"all_ok": true' "$OUT/checks.json" || { echo "CHECKS_NOT_PASSED"; exit 1; }
             $G --split oneoff --arms all,random_all --first 16 && $G --split original --arms none,all,random_all ;;
  main)      N=${3:?N from followup.erase.plan.affordable_n after the pilot}
             $G --split oneoff --arms all,random_all --first "$N" ;;
  secondary) $G --split oneoff --arms loop1,loop4 ;;
  replay)    $G --replay ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "STAGE_EXIT $STAGE $?"
