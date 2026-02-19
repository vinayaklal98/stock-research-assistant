from __future__ import annotations

from fastapi import FastAPI

from app.api.routes.query import router as query_router
from app.api.routes.health import router as health_router

def create_app() -> FastAPI:
    app = FastAPI(title="Stock Research Assistant", version="0.1.0")
    app.include_router(query_router, prefix="/api")
    app.include_router(health_router, prefix="/api")
    return app

app = create_app()