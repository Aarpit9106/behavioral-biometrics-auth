"""
Cryptographic utilities for the Behavioral Biometrics system.

Provides:
- AES-256-GCM encryption/decryption for behavioral data
- HMAC generation/verification for payload integrity
- Biometric template hashing (irreversible feature protection)
"""

import os
import hashlib
import hmac as hmac_module
import base64
import json
from typing import Union
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from app.config import settings

import logging

logger = logging.getLogger(__name__)


class CryptoService:
    """AES-256-GCM encryption service for behavioral biometric data."""

    def __init__(self, key: str = None):
        """
        Initialize with a hex-encoded AES key.
        Key must be 32 hex chars (128-bit) which auto-derives to 256-bit.
        """
        raw_key = bytes.fromhex(key or settings.AES_KEY)
        # Derive a 256-bit key via SHA-256
        self._key = hashlib.sha256(raw_key).digest()
        self._aesgcm = AESGCM(self._key)

    def encrypt(self, data: Union[str, bytes, dict, list]) -> bytes:
        """
        Encrypt data using AES-256-GCM.
        Returns: nonce (12 bytes) + ciphertext + tag
        """
        if isinstance(data, (dict, list)):
            plaintext = json.dumps(data).encode("utf-8")
        elif isinstance(data, str):
            plaintext = data.encode("utf-8")
        else:
            plaintext = data

        nonce = os.urandom(12)  # 96-bit nonce for GCM
        ciphertext = self._aesgcm.encrypt(nonce, plaintext, None)

        return nonce + ciphertext

    def decrypt(self, encrypted_data: bytes) -> bytes:
        """
        Decrypt AES-256-GCM encrypted data.
        Input: nonce (12 bytes) + ciphertext + tag
        """
        if len(encrypted_data) < 12:
            raise ValueError("Invalid encrypted data: too short")

        nonce = encrypted_data[:12]
        ciphertext = encrypted_data[12:]

        return self._aesgcm.decrypt(nonce, ciphertext, None)

    def decrypt_to_json(self, encrypted_data: bytes) -> Union[dict, list]:
        """Decrypt and parse as JSON."""
        plaintext = self.decrypt(encrypted_data)
        return json.loads(plaintext.decode("utf-8"))

    def decrypt_to_str(self, encrypted_data: bytes) -> str:
        """Decrypt and return as string."""
        return self.decrypt(encrypted_data).decode("utf-8")


class HMACService:
    """HMAC-SHA256 for payload integrity verification."""

    def __init__(self, key: str = None):
        self._key = (key or settings.SECRET_KEY).encode("utf-8")

    def generate(self, payload: str) -> str:
        """Generate HMAC-SHA256 signature for a payload string."""
        return hmac_module.new(
            self._key, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    def verify(self, payload: str, signature: str) -> bool:
        """Verify HMAC-SHA256 signature. Uses constant-time comparison."""
        expected = self.generate(payload)
        return hmac_module.compare_digest(expected, signature)


class BiometricTemplateProtection:
    """
    Biometric template protection using feature transformation.
    
    Implements a cancelable biometric scheme:
    - Features are transformed using a user-specific random projection
    - The transformation is irreversible (one-way)
    - If compromised, the template can be revoked and re-issued
      with a new random seed
    
    This provides:
    1. Irreversibility: Cannot recover original features
    2. Unlinkability: Different templates for same user across systems
    3. Revocability: Can re-issue templates if compromised
    """

    def __init__(self, seed: int = None):
        self._seed = seed

    def generate_template_hash(
        self, features: list, user_salt: str
    ) -> str:
        """
        Generate an irreversible hash of the feature vector.
        Uses salted SHA-256 so the same features produce different hashes
        for different users/systems.
        """
        # Quantize features to reduce noise sensitivity
        quantized = [round(f, 2) for f in features]
        feature_str = json.dumps(quantized, sort_keys=True)
        salted = f"{user_salt}:{feature_str}"
        return hashlib.sha256(salted.encode("utf-8")).hexdigest()

    def transform_features(
        self, features: list, user_seed: int, output_dim: int = None
    ) -> list:
        """
        Apply random projection transformation to feature vector.
        
        Uses a user-specific random matrix to project features into
        a transformed space. The transformation is deterministic for
        the same seed but irreversible without knowledge of the seed.
        """
        import numpy as np

        rng = np.random.RandomState(user_seed)
        feature_arr = np.array(features, dtype=np.float64)
        n_features = len(feature_arr)
        out_dim = output_dim or n_features

        # Generate random projection matrix
        projection = rng.randn(n_features, out_dim) / np.sqrt(out_dim)

        # Apply transformation with non-linear activation
        transformed = np.tanh(feature_arr @ projection)

        # Add feature interaction terms (bilinear)
        if out_dim > 4:
            interactions = transformed[:out_dim // 2] * transformed[out_dim // 2:out_dim // 2 * 2]
            transformed = np.concatenate([transformed, interactions])

        return transformed.tolist()


# Module-level singletons
crypto_service = CryptoService()
hmac_service = HMACService()
template_protection = BiometricTemplateProtection()
