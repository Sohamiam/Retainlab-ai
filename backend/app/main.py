"""FastAPI entrypoint with lifespan hooks for DB init + health probes."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.db.mongo import check_mongo_health, close_mongo, ensure_mongo_indexes
from backend.app.db.postgres import check_postgres_health, close_postgres, ensure_vector_extension
from backend.app.experiments.engine import experiment_report


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    await ensure_vector_extension()
    await ensure_mongo_indexes()
    yield
    # --- shutdown ---
    await close_postgres()
    await close_mongo()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RetainLab AI",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["system"])
    async def health():
        try:
            pg = await check_postgres_health()
        except Exception as exc:
            pg = {"postgres": "degraded", "error": type(exc).__name__}
        mg = await check_mongo_health()
        status = "ok" if pg["postgres"] == "ok" and mg["mongo"] == "ok" else "degraded"
        return {"status": status, "postgres": pg, "mongo": mg, "build": "phase-3"}

    @app.get("/", tags=["system"])
    async def root():
        return {"service": "RetainLab AI", "phase": 3, "docs": "/docs"}

    # Plain `def`: FastAPI runs the blocking database call in a worker thread.
    @app.get("/experiments/{experiment_id}", tags=["experiments"])
    def get_experiment(experiment_id: str):
        try:
            report = experiment_report(experiment_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if report is None:
            raise HTTPException(status_code=404, detail="experiment not found")
        return report

    return app


app = create_app()
