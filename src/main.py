"""
FastAPI application entrypoint.

Start with:
    uvicorn src.main:app --reload --port 8000

Or via Docker:
    docker compose up
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import S2SProvider, get_settingsfrom .gateway import telephony_ws_router, web_ws_router
from .observability.telemetry import get_telemetry

# ── Logging setup ─────────────────────────────────────────────────────────────

def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # Quieten noisy third-party loggers
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    _configure_logging(settings.log_level.value)
    logger = logging.getLogger(__name__)

    # Validate required env vars for the chosen provider
    if settings.s2s_provider == S2SProvider.AZURE:
        assert settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY is required for provider=azure"
        assert settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT is required for provider=azure"
    elif settings.s2s_provider == S2SProvider.OPENAI:
        assert settings.openai_api_key, "OPENAI_API_KEY is required for provider=openai"
    elif settings.s2s_provider == S2SProvider.GEMINI:
        assert settings.google_api_key, "GOOGLE_API_KEY is required for provider=gemini"
    elif settings.s2s_provider == S2SProvider.OLLAMA:
        # Soft-check: warn if Ollama is unreachable, but don't crash (it may start later)
        import httpx as _httpx
        try:
            r = _httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
            models = [m["name"] for m in r.json().get("models", [])]
            if models:
                logger.info("ollama_available models=%s", models[:5])
            else:
                logger.warning(
                    "Ollama is running but no models found. "
                    "Pull one with: ollama pull %s", settings.ollama_model
                )
        except Exception:
            logger.warning(
                "Ollama not reachable at %s — start it with: ollama serve",
                settings.ollama_base_url,
            )

    logger.info(
        "startup provider=%s version=%s",
        settings.s2s_provider.value,
        settings.app_version,
    )
    yield
    logger.info("shutdown")


# ── App ───────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/docs" if settings.debug else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    # CORS — tighten origins in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # WebSocket routes
    app.include_router(web_ws_router)
    app.include_router(telephony_ws_router)

    # HTTP endpoints
    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "provider": settings.s2s_provider.value})

    @app.get("/metrics")
    async def metrics() -> JSONResponse:
        return JSONResponse(get_telemetry().get_summary())

    # Serve browser voice client from /client directory
    try:
        app.mount("/", StaticFiles(directory="client", html=True), name="static")
    except RuntimeError:
        pass   # client/ not built yet — OK during backend-only dev

    return app


app = create_app()
