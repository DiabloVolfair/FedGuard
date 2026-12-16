"""Login, current user, and (admin) account management."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from api import auth
from api.auth import CurrentUser, current_user, require_admin
from api.db import get_db
from api.models import User

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginIn(BaseModel):
    username: str
    password: str


class PasswordIn(BaseModel):
    old_password: str
    new_password: str = Field(min_length=6)


@router.post("/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    return auth.login(db, body.username, body.password)


class RefreshIn(BaseModel):
    refresh_token: str


@router.post("/refresh")
def refresh(body: RefreshIn, db: Session = Depends(get_db)):
    """Phase 8c: swap a valid refresh token for a new access token (and a new refresh token)."""
    return auth.refresh(db, body.refresh_token)


@router.get("/me")
def me(user: CurrentUser = Depends(current_user)):
    return user.as_dict()


@router.post("/password")
def change_password(body: PasswordIn, user: CurrentUser = Depends(current_user), db: Session = Depends(get_db)):
    u = db.get(User, user.id)
    if not auth.verify_password(body.old_password, u.password_hash):
        raise HTTPException(400, "Current password is wrong.")
    u.password_hash = auth.hash_password(body.new_password)
    db.commit()
    return {"changed": True}


@router.get("/users", dependencies=[Depends(require_admin)])
def users(db: Session = Depends(get_db)):
    return [{"id": u.id, "username": u.username, "role": u.role, "bank_id": u.bank_id,
             "display_name": u.display_name, "last_login": u.last_login.isoformat() if u.last_login else None}
            for u in db.scalars(select(User).order_by(User.id)).all()]
