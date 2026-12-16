#!/usr/bin/env bash
# Phase 9: copy the prepared datasets (and, optionally, your training results) from your
# laptop to the project's S3 bucket. The server picks them up on its next deploy.
#
#   bash infra/scripts/push_data.sh                 PaySim (needed for the bank portal)
#   bash infra/scripts/push_data.sh paysim sparkov  more datasets
#   WITH_RESULTS=1 bash infra/scripts/push_data.sh  also your runs, so the cloud dashboard
#                                                   shows them and bank scans have a model
# Then: bash infra/scripts/remote.sh deploy
set -euo pipefail
cd "$(dirname "$0")/../.."
PROFILE="${AWS_PROFILE:-fedguard}"
BUCKET="$(cd infra/terraform && terraform output -raw bucket)"
datasets=("${@:-paysim}")
for ds in "${datasets[@]}"; do
  [ -d "data/processed/$ds" ] || { echo "data/processed/$ds not found: prepare it first" >&2; exit 1; }
  echo ">> $ds"
  aws s3 sync "data/processed/$ds" "s3://$BUCKET/data/processed/$ds" --profile "$PROFILE" --only-show-errors
  aws s3 sync "data/partitions/$ds" "s3://$BUCKET/data/partitions/$ds" --profile "$PROFILE" --only-show-errors
done
[ -d data/samples ] && aws s3 sync data/samples "s3://$BUCKET/data/samples" --profile "$PROFILE" --only-show-errors
if [ "${WITH_RESULTS:-0}" = 1 ]; then
  echo ">> experiments/results"
  aws s3 sync experiments/results "s3://$BUCKET/results" --profile "$PROFILE" --only-show-errors
fi
echo ">> done. Now: bash infra/scripts/remote.sh deploy"
