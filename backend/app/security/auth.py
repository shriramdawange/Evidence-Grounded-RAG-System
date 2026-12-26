"""API-key authentication. Keys map to a user and a role in the API_KEYS setting.

This is a deliberately simple identity layer. Replace it with your SSO / JWT provider for production;
route handlers only depend on the Principal returned here, so the change stays in one place.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Depends, Header

from app.config import get_settings
from app.errors import AppError


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str


def current_principal(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Principal:
    if not x_api_key:
        raise AppError("Missing X-API-Key header.", 401)
    for key, (user, role) in get_settings().api_keys.items():
        if hmac.compare_digest(key, x_api_key):
            return Principal(user, role)
    raise AppError("Invalid API key.", 401)


def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
    if principal.role != "admin":
        raise AppError("Administrator role required.", 403)
    return principal
