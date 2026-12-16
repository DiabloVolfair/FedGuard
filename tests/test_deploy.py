"""Phase 9 (AWS deployment) checks that run without an AWS account."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_rds_url_uses_ssl(monkeypatch):
    from fedguard.config import DBConfig

    monkeypatch.delenv("DATABASE_URL", raising=False)
    plain = DBConfig(host="db", sslmode="", url_override="")
    rds = DBConfig(host="x.rds.amazonaws.com", port=5432, db="fedguard", sslmode="require", url_override="")
    assert "sslmode" not in plain.url
    assert rds.url.endswith("@x.rds.amazonaws.com:5432/fedguard?sslmode=require")


@pytest.mark.skipif(not shutil.which("openssl"), reason="openssl not installed")
def test_tls_certificates(tmp_path):
    out = tmp_path / "certs"
    subprocess.run(["bash", str(ROOT / "deploy/make_tls_certs.sh"), str(out), "fl-server", "localhost",
                    "1-2-3-4.sslip.io", "127.0.0.1"], check=True, capture_output=True)
    for f in ["ca.crt", "server/ca.crt", "server/server.crt", "server/server.key"]:
        assert (out / f).is_file(), f
    assert not list(out.rglob("ca.key")), "the CA key must not be kept"
    ok = subprocess.run(["openssl", "verify", "-CAfile", str(out / "ca.crt"), str(out / "server/server.crt")],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    san = subprocess.run(["openssl", "x509", "-in", str(out / "server/server.crt"), "-noout", "-ext",
                          "subjectAltName"], capture_output=True, text=True).stdout
    assert "DNS:fl-server" in san and "DNS:1-2-3-4.sslip.io" in san and "IP Address:127.0.0.1" in san


def _compose_ok() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "compose", "version"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _compose_ok(), reason="docker compose not installed")
def test_aws_compose_file():
    import yaml

    env = {**os.environ, "FG_IMAGE": "123.dkr.ecr.ap-south-1.amazonaws.com/fedguard:abc", "AWS_REGION": "ap-south-1",
           "FG_LOG_GROUP": "/fedguard/containers", "POSTGRES_HOST": "db.rds", "FG_DOMAIN": "1-2-3-4.sslip.io"}
    r = subprocess.run(["docker", "compose", "--env-file", os.devnull, "-f", "docker-compose.yml",
                        "-f", "deploy/docker-compose.aws.yml", "config"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = yaml.safe_load(r.stdout)["services"]
    assert "db" not in s                                  # RDS instead
    assert s["api"].get("ports") in (None, [])            # only Caddy is public
    assert {p["published"] for p in s["caddy"]["ports"]} == {"80", "443"}
    assert s["fl-server"]["environment"]["FG_TLS_DIR"] == "/certs"
    for b in range(1, 6):
        e = s[f"bank-{b}"]["environment"]
        assert e["FG_TLS_CA"] == "/certs/ca.crt" and e["POSTGRES_SSLMODE"] == "require"
        mounts = [v["source"] for v in s[f"bank-{b}"]["volumes"]]
        assert not any(f"bank_{o}.csv" in m for o in range(1, 6) if o != b for m in mounts)  # own file only
    assert all(svc["logging"]["driver"] == "awslogs" for svc in s.values())
