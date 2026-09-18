"""HTTP envelope for domain validation errors.

Shared by ``main`` and ``researchify.router`` so the two endpoints can never
drift: the frontend's error renderer and ``revealNode`` rely on both returning
the identical body shape.
"""
from __future__ import annotations

from fastapi.responses import JSONResponse

from graph import ValidationError

ENVELOPE_KEYS = ("stage", "node_id", "op", "expected", "got", "reason", "hint")


def validation_error_response(e: ValueError) -> JSONResponse:
    """Backward-compat envelope: ``detail`` stays a plain string; structured
    stage/node/op context rides alongside for new clients."""
    if isinstance(e, ValidationError):
        d = e.to_dict()
        content = {"detail": str(e), "error": d}
        content.update({k: d[k] for k in ENVELOPE_KEYS})
        return JSONResponse(status_code=400, content=content)
    return JSONResponse(status_code=400, content={"detail": str(e)})
