"""Phase 8: logins and access control for the dashboard and bank portal.

Roles
    server_admin  runs the federation: sees every run, bank and alert (the Phase 6 dashboard)
    bank_admin    staff of ONE bank: sees only their own bank's data, training, alerts and uploads

How it works
    * Passwords are stored as salted PBKDF2-SHA256 hashes (200,000 iterations), never in plain text.
    * Logging in returns a JSON Web Token (JWT, HS256) signed with FG_SECRET_KEY. The browser
      sends it as ``Authorization: Bearer <token>`` on every request.
    * Every bank endpoint takes the bank id from the token, not from the request, so a bank
      cannot ask for another bank's data.

Both pieces use only Python's standard library (hashlib, hmac), so no extra packages are needed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db
from fedguard.config import CONFIG

ROLES = ("server_admin", "bank_admin")
_ITER = 200_000


# ----------------------------------------------------------------------------- passwords

def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), _ITER).hex()
    return f"pbkdf2_sha256${_ITER}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt, digest = stored.split("$")
    except ValueError:
        return False
    check = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iters)).hex()
    return hmac.compare_digest(check, digest)


# ----------------------------------------------------------------------------- tokens (JWT HS256)

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(claims: dict, hours: float | None = None, minutes: float | None = None) -> str:
    now = int(time.time())
    life = 60 * minutes if minutes is not None else 3600 * (hours or CONFIG.db.token_hours)
    payload = {**claims, "iat": now, "exp": now + int(life)}
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(CONFIG.db.secret_key.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(sig)}"


def decode_token(token: str) -> dict:
    try:
        head, body, sig = token.split(".")
        expected = hmac.new(CONFIG.db.secret_key.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _unb64(sig)):
            raise ValueError("bad signature")
        payload = json.loads(_unb64(body))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid login token. Please log in again.") from exc
    if payload.get("exp", 0) < time.time():
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Your session expired. Please log in again.")
    return payload


# ----------------------------------------------------------------------------- current user

@dataclass
class CurrentUser:
    id: int
    username: str
    role: str
    bank_id: int | None
    display_name: str

    @property
    def is_admin(self) -> bool:
        return self.role == "server_admin"

    def as_dict(self) -> dict:
        return {"id": self.id, "username": self.username, "role": self.role, "bank_id": self.bank_id,
                "display_name": self.display_name}


_bearer = HTTPBearer(auto_error=False)


def _user_from_token(token: str | None, db: Session) -> CurrentUser:
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Please log in.",
                            headers={"WWW-Authenticate": "Bearer"})
    claims = decode_token(token)
    if claims.get("typ") == "refresh":  # a refresh token can only be used at /api/auth/refresh
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Use the access token here.")
    from api.models import User

    u = db.get(User, int(claims["sub"]))
    if u is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "This account no longer exists.")
    return CurrentUser(u.id, u.username, u.role, u.bank_id, u.display_name)


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
                 db: Session = Depends(get_db)) -> CurrentUser:
    return _user_from_token(creds.credentials if creds else None, db)


def require_admin(user: CurrentUser = Depends(current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the federation (server) admin can see this.")
    return user


def bank_scope(bank_id: int | None = Query(None, description="server admin only: which bank to view"),
               user: CurrentUser = Depends(current_user)) -> int:
    """The bank a request is about. A bank admin is always locked to their own bank."""
    if user.is_admin:
        if bank_id is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose a bank (?bank_id=...)")
        return bank_id
    if bank_id is not None and bank_id != user.bank_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You can only see your own bank's data.")
    return int(user.bank_id)


def ws_user(token: str | None, db: Session) -> CurrentUser:
    """WebSockets cannot send headers from the browser, so the token comes as ?token=..."""
    return _user_from_token(token, db)


# ----------------------------------------------------------------------------- first-run accounts

def seed_users(db: Session, num_banks: int | None = None) -> list[str]:
    """Create the default accounts if there are none yet: admin + bank1..bankN."""
    from api.models import User

    if db.scalars(select(User)).first() is not None:
        return []
    n = num_banks or CONFIG.fl.num_banks
    created = [User(username="admin", password_hash=hash_password(CONFIG.db.admin_password),
                    role="server_admin", bank_id=None, display_name="Federation admin")]
    for b in range(1, n + 1):
        created.append(User(username=f"bank{b}", password_hash=hash_password(CONFIG.db.bank_password),
                            role="bank_admin", bank_id=b, display_name=f"Bank {b} admin"))
    db.add_all(created)
    db.commit()
    return [u.username for u in created]


def login(db: Session, username: str, password: str) -> dict:
    from api.models import User

    u = db.scalars(select(User).where(User.username == username.strip().lower())).first()
    if u is None or not verify_password(password, u.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong username or password.")
    u.last_login = datetime.now(timezone.utc)
    db.commit()
    return issue_tokens(u)


# ----------------------------------------------------------------------------- Phase 8c: sessions
#
# Login gives two tokens:
#   access token   short-lived (FG_ACCESS_MINUTES, default 30 min), sent with every request
#   refresh token  longer (FG_TOKEN_HOURS, default 12 h), used only to get a new access token
# The dashboard refreshes silently while you use it; when the refresh token expires (or the
# password was changed, which invalidates it) you are logged out.

def _password_stamp(password_hash: str) -> str:
    return hashlib.sha256(password_hash.encode()).hexdigest()[:12]


def issue_tokens(u) -> dict:
    user = CurrentUser(u.id, u.username, u.role, u.bank_id, u.display_name)
    base = {"sub": str(u.id), "role": u.role, "bank_id": u.bank_id}
    minutes = CONFIG.db.access_minutes
    return {"token": create_token({**base, "typ": "access"}, minutes=minutes),
            "refresh_token": create_token({"sub": str(u.id), "typ": "refresh",
                                           "pw": _password_stamp(u.password_hash)}),
            "expires_in": int(minutes * 60), "user": user.as_dict()}


def refresh(db: Session, refresh_token: str) -> dict:
    from api.models import User

    claims = decode_token(refresh_token)
    if claims.get("typ") != "refresh":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not a refresh token.")
    u = db.get(User, int(claims["sub"]))
    if u is None or claims.get("pw") != _password_stamp(u.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Your session ended (password changed). Please log in again.")
    return issue_tokens(u)
