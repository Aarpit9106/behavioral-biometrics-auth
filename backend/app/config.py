"""
Configuration management for the Behavioral Biometrics Auth system.
Uses pydantic-settings for type-safe environment variable loading.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import secrets


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ── Application ──────────────────────────────────────────────
    APP_NAME: str = "Behavioral Biometrics Auth"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── Database ─────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./biometrics.db"

    # ── Security ─────────────────────────────────────────────────
    SECRET_KEY: str = Field(default_factory=lambda: secrets.token_hex(32))
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # ── Encryption ───────────────────────────────────────────────
    AES_KEY: str = Field(default_factory=lambda: secrets.token_hex(16))

    # ── Rate Limiting ────────────────────────────────────────────
    RATE_LIMIT_AUTH: str = "10/minute"
    RATE_LIMIT_GENERAL: str = "60/minute"

    # ── ML Configuration ─────────────────────────────────────────
    MIN_ENROLLMENT_SAMPLES: int = 5
    MAX_ENROLLMENT_SAMPLES: int = 20
    TYPING_PHRASE: str = "The quick brown fox jumps over the lazy dog"
    MODEL_STORAGE_PATH: str = "./trained_models"

    # ── Continuous Auth ──────────────────────────────────────────
    CONTINUOUS_AUTH_WINDOW_SIZE: int = 50
    CONTINUOUS_AUTH_CHECK_INTERVAL: int = 30
    CONFIDENCE_DECAY_RATE: float = 0.05
    DRIFT_CUSUM_THRESHOLD: float = 5.0

    # ── Adaptive Learning ────────────────────────────────────────
    ADAPTIVE_UPDATE_THRESHOLD: float = 0.85
    MAX_UPDATES_PER_SESSION: int = 1
    RETRAIN_SAMPLE_THRESHOLD: int = 10
    MAX_CENTROID_DRIFT_SIGMA: float = 2.0

    # ── Replay Attack Prevention ─────────────────────────────────
    NONCE_TTL_SECONDS: int = 300
    MAX_TIMESTAMP_SKEW_SECONDS: int = 30

    # ── CORS ─────────────────────────────────────────────────────
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
