#!/usr/bin/env bash
# Phase 9: certificates for TLS between the banks and the Flower server.
#
#   bash deploy/make_tls_certs.sh <out_dir> <name> [<name> ...]
#
# Makes a private certificate authority (CA) and a server certificate valid for every
# <name> given (DNS names or IP addresses), e.g.
#   bash deploy/make_tls_certs.sh certs fl-server localhost 13-233-1-2.sslip.io
#
# Output:
#   <out_dir>/ca.crt               give this to every bank (it checks the server with it)
#   <out_dir>/server/ca.crt        \
#   <out_dir>/server/server.crt     > mounted into the fl-server container only
#   <out_dir>/server/server.key    /  (private key: never leaves the server)
set -euo pipefail
out="${1:?usage: make_tls_certs.sh <out_dir> <name> [<name> ...]}"; shift
[ $# -ge 1 ] || { echo "give at least one server name, e.g. fl-server" >&2; exit 1; }
mkdir -p "$out/server"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

san=""; i=1; j=1
for n in "$@"; do
  if [[ "$n" =~ ^[0-9.]+$ ]]; then san+="IP.$j = $n"$'\n'; j=$((j+1))
  else san+="DNS.$i = $n"$'\n'; i=$((i+1)); fi
done
cat > "$tmp/ext.cnf" <<CNF
basicConstraints = CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt
[alt]
$san
CNF

openssl req -x509 -newkey rsa:3072 -nodes -days 825 -subj "/CN=FedGuard CA" \
  -keyout "$tmp/ca.key" -out "$out/ca.crt" 2>/dev/null
openssl req -newkey rsa:3072 -nodes -subj "/CN=$1" \
  -keyout "$out/server/server.key" -out "$tmp/server.csr" 2>/dev/null
openssl x509 -req -in "$tmp/server.csr" -CA "$out/ca.crt" -CAkey "$tmp/ca.key" -CAcreateserial \
  -days 825 -sha256 -extfile "$tmp/ext.cnf" -out "$out/server/server.crt" 2>/dev/null
cp "$out/ca.crt" "$out/server/ca.crt"
chmod 600 "$out/server/server.key"
echo "TLS certificates written to $out (server names: $*). The CA key was thrown away."
