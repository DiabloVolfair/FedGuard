#!/usr/bin/env bash
# Phase 9: one federated training run ON THE EC2 SERVER (Flower server + 5 bank containers,
# TLS between them). Same idea as scripts/docker_fl.sh on your laptop. Runs as root.
#
#   train.sh [FG_SETTING=value ...]
#   train.sh FG_NUM_ROUNDS=5 FG_ATTACK_TYPE=scaling FG_MALICIOUS_BANKS=2 FG_DEFENSE=fedguard
#
# Watch it live on the dashboard. Finished runs are copied to S3 (results/).
set -euo pipefail
source /opt/fedguard/env.sh
cd /opt/fedguard
for kv in "$@"; do
  [[ "$kv" =~ ^FG_[A-Z0-9_]+=[A-Za-z0-9_.,:-]*$ ]] || { echo "not a FG_ setting: $kv" >&2; exit 2; }
  export "$kv"
done
DC="docker compose -f docker-compose.yml -f deploy/docker-compose.aws.yml"
status=0
$DC up --no-build --force-recreate --abort-on-container-failure \
  fl-server bank-1 bank-2 bank-3 bank-4 bank-5 || status=$?
$DC rm -f fl-server bank-1 bank-2 bank-3 bank-4 bank-5 >/dev/null 2>&1 || true
aws s3 sync experiments/results/ "s3://$FG_BUCKET/results/" --only-show-errors
echo ">> training finished (exit $status); results copied to s3://$FG_BUCKET/results/"
exit $status
