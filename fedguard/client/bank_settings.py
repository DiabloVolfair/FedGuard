"""Phase 8: apply a bank's own privacy choice (set in its portal) to that bank's client.

A bank admin can choose, on the portal's Privacy page, to always use differential privacy
with its own target epsilon, or to follow the run's setting. The choice is stored in the
``bank_settings`` table; each bank reads ONLY its own row when training starts.
If the database is off or unreachable, the run's settings are used unchanged.
"""

from __future__ import annotations

from dataclasses import replace

from fedguard.config import Config


def own_privacy(bank_id: int, cfg: Config) -> dict | None:
    if not cfg.db.logging_enabled:
        return None
    try:
        from sqlalchemy import create_engine, text

        eng = create_engine(cfg.db.url, pool_pre_ping=True)
        with eng.connect() as c:
            row = c.execute(text("SELECT dp_mode, target_epsilon FROM bank_settings WHERE bank_id = :b"),
                            {"b": bank_id}).first()
        eng.dispose()
    except Exception:  # noqa: BLE001  (no table yet, database down, ...)
        return None
    if row is None or row[0] == "default":
        return None
    return {"dp_mode": row[0], "target_epsilon": float(row[1])}


def apply_bank_settings(bank_id: int, cfg: Config) -> tuple[Config, str | None]:
    """Config for this bank's client + a note to print (None if nothing changed)."""
    s = own_privacy(bank_id, cfg)
    if s is None:
        return cfg, None
    if s["dp_mode"] == "on":
        priv = replace(cfg.privacy, dp_enabled=True, target_epsilon=s["target_epsilon"])
        note = f"bank's own setting: differential privacy ON, target epsilon {s['target_epsilon']}"
    else:
        priv = replace(cfg.privacy, dp_enabled=False)
        note = "bank's own setting: differential privacy OFF"
    return replace(cfg, privacy=priv), note
