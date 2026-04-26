"""
Security service — JWT auth, replay prevention, rate limiting.
"""

import time
import secrets
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict
from collections import OrderedDict
from threading import Lock

from jose import jwt, JWTError
from passlib.context import CryptContext
from fastapi import HTTPException, status, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.database_models import User

import logging

logger = logging.getLogger(__name__)

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Bearer token extractor
security_scheme = HTTPBearer()


class JWTService:
    """JWT token management with RS256/HS256."""

    @staticmethod
    def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
        to_encode = data.copy()
        expire = datetime.now(timezone.utc) + (
            expires_delta or timedelta(minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)
        )
        to_encode.update({"exp": expire, "type": "access"})
        return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)

    @staticmethod
    def create_refresh_token(data: dict) -> str:
        to_encode = data.copy()
        expire = datetime.now(timezone.utc) + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)
        to_encode.update({"exp": expire, "type": "refresh"})
        return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)

    @staticmethod
    def decode_token(token: str) -> dict:
        try:
            payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
            return payload
        except JWTError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid token: {str(e)}",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        return pwd_context.verify(plain_password, hashed_password)

    @staticmethod
    def hash_password(password: str) -> str:
        return pwd_context.hash(password)


class NonceStore:
    """
    Thread-safe TTL nonce store for replay attack prevention.
    
    Uses an ordered dict with TTL expiration to track seen nonces.
    Rejects any nonce that has been seen before within the TTL window.
    """

    def __init__(self, ttl_seconds: int = None, max_size: int = 10000):
        self._ttl = ttl_seconds or settings.NONCE_TTL_SECONDS
        self._max_size = max_size
        self._store: OrderedDict[str, float] = OrderedDict()
        self._lock = Lock()

    def check_and_store(self, nonce: str) -> bool:
        """
        Check if nonce is valid (not seen before). If valid, store it.
        Returns True if nonce is fresh, False if replay detected.
        """
        now = time.time()

        with self._lock:
            # Cleanup expired nonces
            self._cleanup(now)

            # Check for replay
            if nonce in self._store:
                logger.warning(f"Replay attack detected: nonce={nonce[:8]}...")
                return False

            # Store nonce
            self._store[nonce] = now

            # Enforce max size
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

            return True

    def _cleanup(self, now: float):
        """Remove expired nonces."""
        expired = []
        for nonce, timestamp in self._store.items():
            if now - timestamp > self._ttl:
                expired.append(nonce)
            else:
                break  # OrderedDict is chronological

        for nonce in expired:
            del self._store[nonce]


class ReplayProtection:
    """
    Anti-replay protection combining nonce checking and timestamp validation.
    """

    def __init__(self):
        self._nonce_store = NonceStore()

    def validate(self, nonce: str, client_timestamp: float) -> bool:
        """
        Validate a request against replay attacks.
        
        Checks:
        1. Client timestamp is within acceptable skew
        2. Nonce has not been seen before
        """
        now = time.time() * 1000  # Convert to ms to match client timestamps

        # Check timestamp skew
        skew = abs(now - client_timestamp) / 1000  # Back to seconds
        if skew > settings.MAX_TIMESTAMP_SKEW_SECONDS:
            logger.warning(f"Timestamp skew too large: {skew:.1f}s")
            return False

        # Check nonce uniqueness
        return self._nonce_store.check_and_store(nonce)


# ── Dependency Injection ─────────────────────────────────────────

jwt_service = JWTService()
replay_protection = ReplayProtection()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency to extract and verify the current user from JWT."""
    payload = jwt_service.decode_token(credentials.credentials)

    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type",
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )

    user = db.query(User).filter(User.id == int(user_id)).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    return user


def generate_session_token() -> str:
    """Generate a cryptographically secure session token."""
    return secrets.token_urlsafe(48)
