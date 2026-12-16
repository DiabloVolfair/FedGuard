#!/usr/bin/env bash
# Run one more federated training in Docker (server + 5 bank containers),
# keeping the database and dashboard running. Any FG_* setting can be passed in front:
#
#   ./scripts/docker_fl.sh                                        # settings from .env
#   FG_NUM_ROUNDS=10 ./scripts/docker_fl.sh
#   FG_ATTACK_TYPE=scaling FG_MALICIOUS_BANKS=2 FG_DEFENSE=fedguard ./scripts/docker_fl.sh
#   FG_DP_ENABLED=true FG_DP_TARGET_EPSILON=5 ./scripts/docker_fl.sh
#   FG_SECURE_AGG_ENABLED=true ./scripts/docker_fl.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export FG_UID="$(id -u)" FG_GID="$(id -g)"
docker compose build            # picks up code changes (fast when nothing changed)
docker compose up -d db api
docker compose up --force-recreate --abort-on-container-failure \
  fl-server bank-1 bank-2 bank-3 bank-4 bank-5
