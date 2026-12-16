"""Module 6 backend: FastAPI service for the FedGuard dashboard.

Start (from the FedGuard folder, .venv active, PostgreSQL running):
    python -m api.main
API docs: http://localhost:8000/docs   Dashboard: http://localhost:8000 (after `npm run build`)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.auth import require_admin, seed_users
from api.db import init_db, session
from api.routes import auth as auth_routes
from api.routes import bank, ops, overview, runs
from fedguard.config import CONFIG


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_db()
        with session() as s:
            created = seed_users(s)
        if created:
            print(f">> Created logins: {', '.join(created)}. Passwords: FG_ADMIN_PASSWORD / FG_BANK_PASSWORD "
                  "in .env (defaults admin123 / bank123). Change them after the first login.")
    except Exception as exc:  # noqa: BLE001
        print(f"!! Could not reach the database ({exc.__class__.__name__}). "
              "Start it with: docker compose up -d db")
    yield


app = FastAPI(title="FedGuard API", version="1.0",
              description="Monitoring & analytics for privacy-preserving federated fraud detection",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(auth_routes.router)
app.include_router(runs.router, dependencies=[Depends(require_admin)])  # federation admin only
app.include_router(overview.router)
app.include_router(bank.router)                                          # Phase 8 bank portal
app.include_router(ops.router, dependencies=[Depends(require_admin)])   # Phase 8b operations

_dist = CONFIG.paths.root / "dashboard" / "dist"
if _dist.exists():  # serve the built React dashboard from the same address
    app.mount("/", StaticFiles(directory=_dist, html=True), name="dashboard")


def main():
    import uvicorn

    uvicorn.run("api.main:app", host=os.environ.get("API_HOST", "127.0.0.1"), port=CONFIG.db.api_port, reload=False)


if __name__ == "__main__":
    main()
