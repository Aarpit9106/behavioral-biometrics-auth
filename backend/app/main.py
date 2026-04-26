"""
FastAPI Application Entry Point.

Production-grade setup with:
- CORS middleware
- Rate limiting (slowapi)
- Structured logging
- Database initialization
- All route registrations
"""

import os
import logging
import structlog
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.database import init_db

# ── Logging Setup ────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Rate Limiter ─────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)

# ── Lifespan ─────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Initialize database
    init_db()
    logger.info("Database initialized")

    # Create model storage directory
    os.makedirs(settings.MODEL_STORAGE_PATH, exist_ok=True)

    yield

    logger.info("Shutting down")

# ── App Creation ─────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-grade behavioral biometrics authentication system "
        "using keystroke dynamics with ML ensemble models."
    ),
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global Exception Handler ────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

# ── Route Registration ───────────────────────────────────────────

from app.routes.auth import router as auth_router
from app.routes.enrollment import router as enrollment_router
from app.routes.training import router as training_router
from app.routes.verification import router as verification_router
from app.routes.admin import router as admin_router

app.include_router(auth_router)
app.include_router(enrollment_router)
app.include_router(training_router)
app.include_router(verification_router)
app.include_router(admin_router)

# ── Health Check ─────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "name": settings.APP_NAME,
    }

@app.get("/", tags=["System"])
async def root():
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
