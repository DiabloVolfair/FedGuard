#!/usr/bin/env bash
# Phase 9: (re)deploy FedGuard ON THE EC2 SERVER. Runs as root.
# Called by GitHub Actions after every push to main (through AWS Systems Manager),
# by the server's first boot, and by `bash infra/scripts/remote.sh deploy` from your laptop.
#
#   deploy.sh [image_tag]      default: latest
#
# Steps: fetch the compose files and data from S3, write .env from Secrets Manager,
# make TLS certificates once, pull the image from ECR, restart the API and Caddy.
set -euo pipefail
main() {   # wrapped in a function: this file replaces itself from S3 while it runs
source /opt/fedguard/env.sh      # written by Terraform (user_data): bucket, region, RDS host, ...
TAG="${1:-latest}"
cd /opt/fedguard

echo ">> files and data from s3://$FG_BUCKET"
aws s3 sync "s3://$FG_BUCKET/app/" /opt/fedguard/ --only-show-errors
aws s3 sync "s3://$FG_BUCKET/data/" /opt/fedguard/data/ --only-show-errors
aws s3 sync "s3://$FG_BUCKET/results/" /opt/fedguard/experiments/results/ --only-show-errors
mkdir -p data/uploads/bank_{1,2,3,4,5} experiments/results
chown -R 1000:1000 data experiments

if [ ! -f certs/ca.crt ]; then
  echo ">> TLS certificates for the Flower server"
  bash deploy/make_tls_certs.sh certs fl-server localhost "$FG_DOMAIN"
  aws s3 cp certs/ca.crt "s3://$FG_BUCKET/public/ca.crt" --only-show-errors  # for a bank outside AWS
fi
chown -R 1000:1000 certs

echo ">> settings (.env) from Secrets Manager"
umask 077
{
  aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$FG_SECRET_ID" \
    --query SecretString --output text | jq -r 'to_entries[] | "\(.key)=\(.value)"'
  cat <<ENV
POSTGRES_HOST=$POSTGRES_HOST
POSTGRES_USER=$POSTGRES_USER
POSTGRES_DB=$POSTGRES_DB
POSTGRES_SSLMODE=require
AWS_REGION=$AWS_REGION
FG_LOG_GROUP=$FG_LOG_GROUP
FG_DOMAIN=$FG_DOMAIN
FG_IMAGE=$FG_ECR_REPO:$TAG
FG_UID=1000
FG_GID=1000
FG_DB_LOGGING=true
ENV
  # optional training defaults you can change: s3://<bucket>/app/settings.env
  [ -f settings.env ] && cat settings.env
} > .env
umask 022

echo ">> image $FG_ECR_REPO:$TAG"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${FG_ECR_REPO%%/*}" >/dev/null
DC="docker compose -f docker-compose.yml -f deploy/docker-compose.aws.yml"
$DC pull --quiet api caddy
$DC up -d --no-build --remove-orphans api caddy

echo ">> waiting for the API"
for i in $(seq 1 40); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' fedguard-api 2>/dev/null)" = healthy ]; then
    $DC exec -T api python -m api.import_runs || true   # runs copied from your laptop show on the dashboard
    docker image prune -f >/dev/null
    echo ">> FedGuard is up: https://$FG_DOMAIN"
    exit 0
  fi
  sleep 5
done
echo "!! the API did not become healthy; last log lines:"; docker logs --tail 40 fedguard-api; exit 1
}
main "$@"; exit
