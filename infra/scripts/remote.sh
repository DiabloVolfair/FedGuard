#!/usr/bin/env bash
# Phase 9: run FedGuard commands on the AWS server from your laptop, through AWS Systems
# Manager (no SSH needed). Reads the server's id from Terraform's output.
#
#   bash infra/scripts/remote.sh deploy                 pull the latest image and restart
#   bash infra/scripts/remote.sh train [FG_X=y ...]     start a federated run (5 banks, TLS)
#       e.g. bash infra/scripts/remote.sh train FG_NUM_ROUNDS=5 FG_ATTACK_TYPE=scaling FG_DEFENSE=fedguard
#   bash infra/scripts/remote.sh train-log              last lines of the current/last run
#   bash infra/scripts/remote.sh status                 containers, disk, memory
#   bash infra/scripts/remote.sh logs [api|caddy|...]   last 80 log lines of a container
#   bash infra/scripts/remote.sh setup-log              the server's first-boot log
set -euo pipefail
cd "$(dirname "$0")/../terraform"
PROFILE="${AWS_PROFILE:-fedguard}"
ID="$(terraform output -raw instance_id)"
REGION="$(terraform output -raw region)"
cmd="${1:-status}"; shift || true

case "$cmd" in
  deploy)    script="/opt/fedguard/deploy/deploy.sh latest" ;;
  train)
    for kv in "$@"; do
      [[ "$kv" =~ ^FG_[A-Z0-9_]+=[A-Za-z0-9_.,:-]*$ ]] || { echo "not a FG_ setting: $kv" >&2; exit 2; }
    done
    script="nohup /opt/fedguard/deploy/train.sh $* > /var/log/fedguard-train.log 2>&1 &
echo 'Training started. Watch it on the dashboard, or: bash infra/scripts/remote.sh train-log'" ;;
  train-log) script="tail -n 40 /var/log/fedguard-train.log" ;;
  status)    script="docker ps --format 'table {{.Names}}\t{{.Status}}'; echo; df -h / | tail -1; free -h | head -2" ;;
  logs)      script="docker logs --tail 80 fedguard-${1:-api} 2>&1" ;;
  setup-log) script="tail -n 60 /var/log/fedguard-setup.log" ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac

params="$(python3 -c 'import json,sys; print(json.dumps({"commands": [sys.argv[1]], "executionTimeout": ["3600"]}))' "$script")"
cid="$(aws ssm send-command --profile "$PROFILE" --region "$REGION" --instance-ids "$ID" \
  --document-name AWS-RunShellScript --parameters "$params" --query Command.CommandId --output text)"
echo ">> $cmd on $ID (command $cid)"
for i in $(seq 1 180); do
  st="$(aws ssm get-command-invocation --profile "$PROFILE" --region "$REGION" --command-id "$cid" \
        --instance-id "$ID" --query Status --output text 2>/dev/null || echo Pending)"
  case "$st" in Pending|InProgress|Delayed) sleep 5 ;; *) break ;; esac
done
aws ssm get-command-invocation --profile "$PROFILE" --region "$REGION" --command-id "$cid" --instance-id "$ID" \
  --query '[Status, StandardOutputContent, StandardErrorContent]' --output text
