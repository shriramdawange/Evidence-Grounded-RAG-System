from __future__ import annotations

from fastapi import APIRouter, Depends

from app.db import repositories as repo
from app.security.auth import Principal, require_admin

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/audit")
def audit_log(limit: int = 200, _: Principal = Depends(require_admin)):
    return {"events": repo.list_audit(min(max(limit, 1), 1000))}
