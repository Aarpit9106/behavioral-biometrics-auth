"""
Advanced Synthetic Data Generator for Keystroke Dynamics.

Generates realistic typing data with configurable:
- User profiles (fast/slow/moderate typists)
- Noise injection (simulate real-world variance)
- Attack simulation (impostor patterns)

Used for testing, training, and demonstration without requiring real users.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import string
import json

import logging

logger = logging.getLogger(__name__)


@dataclass
class TypistProfile:
    """
    Simulated typist profile with behavioral characteristics.
    
    Parameters define the statistical distribution of timing features,
    allowing generation of consistent, realistic typing patterns.
    """
    name: str
    # Dwell time distribution (ms)
    dwell_mean: float
    dwell_std: float
    # Flight time distribution (ms)
    flight_mean: float
    flight_std: float
    # Typing speed (WPM)
    wpm_mean: float
    wpm_std: float
    # Error rate (probability of correction per keystroke)
    error_rate: float
    # Pause probability (probability of a long pause between keys)
    pause_probability: float
    pause_duration_mean: float  # ms
    # Consistency (lower = more consistent typist)
    consistency_factor: float


# Pre-defined realistic typist profiles
TYPIST_PROFILES = {
    "fast_professional": TypistProfile(
        name="Fast Professional Typist",
        dwell_mean=75, dwell_std=15,
        flight_mean=45, flight_std=20,
        wpm_mean=85, wpm_std=8,
        error_rate=0.02,
        pause_probability=0.03,
        pause_duration_mean=300,
        consistency_factor=0.8,
    ),
    "moderate_typist": TypistProfile(
        name="Moderate Typist",
        dwell_mean=110, dwell_std=25,
        flight_mean=80, flight_std=35,
        wpm_mean=55, wpm_std=12,
        error_rate=0.05,
        pause_probability=0.08,
        pause_duration_mean=500,
        consistency_factor=1.0,
    ),
    "slow_typist": TypistProfile(
        name="Slow/Hunt-and-Peck Typist",
        dwell_mean=160, dwell_std=45,
        flight_mean=200, flight_std=80,
        wpm_mean=25, wpm_std=8,
        error_rate=0.08,
        pause_probability=0.15,
        pause_duration_mean=800,
        consistency_factor=1.5,
    ),
    "irregular_typist": TypistProfile(
        name="Irregular/Distracted Typist",
        dwell_mean=120, dwell_std=60,
        flight_mean=150, flight_std=100,
        wpm_mean=40, wpm_std=20,
        error_rate=0.10,
        pause_probability=0.20,
        pause_duration_mean=1200,
        consistency_factor=2.0,
    ),
}


class SyntheticDataGenerator:
    """
    Generates realistic synthetic keystroke timing data.
    
    Design: Uses per-key timing variation based on keyboard layout position,
    hand alternation effects, and common digraph patterns to produce
    data that closely mirrors real typing behavior.
    """

    # Key-specific dwell time modifiers (some keys are naturally held longer)
    KEY_DWELL_MODIFIERS = {
        " ": 1.3,    # Space bar is held slightly longer
        "a": 0.95,   # Home row keys are faster
        "s": 0.95, "d": 0.95, "f": 0.95,
        "j": 0.95, "k": 0.95, "l": 0.95,
        "q": 1.15, "z": 1.2, "x": 1.15,  # Corner keys are slower
        "p": 1.1, "m": 1.05,
    }

    # Common digraphs that are typed faster (practiced motor sequences)
    FAST_DIGRAPHS = {
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
        "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    }

    def __init__(self, seed: int = None):
        self._rng = np.random.RandomState(seed)

    def generate_user_profile(self) -> TypistProfile:
        """Generate a random but realistic user profile."""
        dwell_mean = self._rng.uniform(60, 180)
        flight_mean = self._rng.uniform(30, 250)
        wpm = self._rng.uniform(20, 100)

        return TypistProfile(
            name=f"synthetic_user_{self._rng.randint(10000)}",
            dwell_mean=dwell_mean,
            dwell_std=dwell_mean * self._rng.uniform(0.15, 0.4),
            flight_mean=flight_mean,
            flight_std=flight_mean * self._rng.uniform(0.2, 0.5),
            wpm_mean=wpm,
            wpm_std=wpm * self._rng.uniform(0.05, 0.15),
            error_rate=self._rng.uniform(0.01, 0.12),
            pause_probability=self._rng.uniform(0.02, 0.20),
            pause_duration_mean=self._rng.uniform(200, 1500),
            consistency_factor=self._rng.uniform(0.5, 2.0),
        )

    def generate_typing_session(
        self,
        phrase: str,
        profile: TypistProfile,
        add_noise: bool = True,
        noise_level: float = 1.0,
    ) -> List[Dict]:
        """
        Generate a complete typing session for a given phrase and profile.
        
        Args:
            phrase: The text being typed
            profile: Typist behavior profile
            add_noise: Whether to add realistic noise
            noise_level: Noise multiplier (0 = no noise, 2 = high noise)
            
        Returns:
            List of keystroke events {key, event_type, timestamp}
        """
        events = []
        current_time = 0.0  # Start at t=0

        chars = list(phrase)
        i = 0

        while i < len(chars):
            char = chars[i]
            key = char

            # Compute dwell time for this key
            modifier = self.KEY_DWELL_MODIFIERS.get(char.lower(), 1.0)
            dwell = max(
                10,
                self._rng.normal(
                    profile.dwell_mean * modifier,
                    profile.dwell_std * profile.consistency_factor * noise_level
                )
            )

            # Simulate error and correction
            if add_noise and self._rng.random() < profile.error_rate:
                # Type wrong key, then backspace, then correct key
                wrong_key = self._rng.choice(list(string.ascii_lowercase))
                wrong_dwell = max(10, self._rng.normal(profile.dwell_mean * 0.8, profile.dwell_std))

                events.append({"key": wrong_key, "event_type": "keydown", "timestamp": current_time})
                events.append({"key": wrong_key, "event_type": "keyup", "timestamp": current_time + wrong_dwell})

                current_time += wrong_dwell + max(20, self._rng.normal(100, 30))

                # Backspace
                bs_dwell = max(10, self._rng.normal(profile.dwell_mean * 0.6, profile.dwell_std * 0.5))
                events.append({"key": "Backspace", "event_type": "keydown", "timestamp": current_time})
                events.append({"key": "Backspace", "event_type": "keyup", "timestamp": current_time + bs_dwell})

                current_time += bs_dwell + max(20, self._rng.normal(80, 25))

            # Key down
            events.append({"key": key, "event_type": "keydown", "timestamp": current_time})

            # Key up
            events.append({"key": key, "event_type": "keyup", "timestamp": current_time + dwell})

            # Compute flight time to next key
            if i < len(chars) - 1:
                next_char = chars[i + 1]
                digraph = (char + next_char).lower()

                # Fast digraphs get shorter flight times
                if digraph in self.FAST_DIGRAPHS:
                    flight_modifier = 0.7
                else:
                    flight_modifier = 1.0

                # Random pause simulation
                if add_noise and self._rng.random() < profile.pause_probability:
                    pause = max(
                        100,
                        self._rng.exponential(profile.pause_duration_mean)
                    )
                    flight = pause
                else:
                    flight = max(
                        5,
                        self._rng.normal(
                            profile.flight_mean * flight_modifier,
                            profile.flight_std * profile.consistency_factor * noise_level
                        )
                    )

                current_time += dwell + flight
            else:
                current_time += dwell

            i += 1

        return events

    def generate_enrollment_dataset(
        self,
        phrase: str,
        profile: TypistProfile,
        n_samples: int = 10,
        noise_level: float = 1.0,
    ) -> List[List[Dict]]:
        """Generate multiple typing samples for enrollment."""
        return [
            self.generate_typing_session(phrase, profile, add_noise=True, noise_level=noise_level)
            for _ in range(n_samples)
        ]

    def generate_impostor_samples(
        self,
        phrase: str,
        genuine_profile: TypistProfile,
        n_impostors: int = 5,
        n_samples_each: int = 5,
    ) -> List[List[Dict]]:
        """
        Generate impostor typing samples for training negative class.
        
        Creates samples from profiles that differ significantly from
        the genuine user's profile to provide clear negative examples.
        """
        impostor_samples = []

        for _ in range(n_impostors):
            # Create impostor profile that differs from genuine
            impostor = self._create_different_profile(genuine_profile)

            for _ in range(n_samples_each):
                session = self.generate_typing_session(
                    phrase, impostor, add_noise=True, noise_level=1.5
                )
                impostor_samples.append(session)

        return impostor_samples

    def generate_attack_samples(
        self,
        phrase: str,
        target_profile: TypistProfile,
        attack_type: str = "statistical",
        n_samples: int = 10,
    ) -> List[List[Dict]]:
        """
        Generate attack simulation samples.
        
        Attack types:
        - "statistical": Attacker knows statistical properties of target's typing
        - "replay_modified": Slightly modified replay of genuine samples
        - "random": Random timing (script/bot attack)
        """
        samples = []

        for _ in range(n_samples):
            if attack_type == "statistical":
                # Attacker has approximate knowledge of target's mean timings
                # but cannot perfectly replicate variance patterns
                attack_profile = TypistProfile(
                    name="statistical_attacker",
                    dwell_mean=target_profile.dwell_mean * self._rng.uniform(0.9, 1.1),
                    dwell_std=target_profile.dwell_std * 1.5,  # Higher variance
                    flight_mean=target_profile.flight_mean * self._rng.uniform(0.9, 1.1),
                    flight_std=target_profile.flight_std * 1.5,
                    wpm_mean=target_profile.wpm_mean,
                    wpm_std=target_profile.wpm_std * 2,
                    error_rate=0.01,
                    pause_probability=0.02,
                    pause_duration_mean=200,
                    consistency_factor=2.0,
                )
                samples.append(
                    self.generate_typing_session(phrase, attack_profile, noise_level=0.5)
                )

            elif attack_type == "replay_modified":
                # Generate genuine-like sample then perturb timings
                base = self.generate_typing_session(phrase, target_profile, noise_level=0.3)
                for event in base:
                    event["timestamp"] += self._rng.normal(0, 15)
                samples.append(base)

            elif attack_type == "random":
                # Bot/script with uniform random timing
                bot_profile = TypistProfile(
                    name="bot",
                    dwell_mean=100, dwell_std=5,    # Very consistent (robotic)
                    flight_mean=100, flight_std=5,
                    wpm_mean=60, wpm_std=1,
                    error_rate=0.0,
                    pause_probability=0.0,
                    pause_duration_mean=0,
                    consistency_factor=0.1,
                )
                samples.append(
                    self.generate_typing_session(phrase, bot_profile, add_noise=False)
                )

        return samples

    def _create_different_profile(self, reference: TypistProfile) -> TypistProfile:
        """Create a profile that is meaningfully different from the reference."""
        # Shift parameters by at least 30% in either direction
        direction = self._rng.choice([-1, 1])
        shift = self._rng.uniform(0.3, 0.8)

        return TypistProfile(
            name="impostor",
            dwell_mean=max(30, reference.dwell_mean * (1 + direction * shift)),
            dwell_std=reference.dwell_std * self._rng.uniform(0.5, 2.0),
            flight_mean=max(10, reference.flight_mean * (1 + direction * shift * 0.8)),
            flight_std=reference.flight_std * self._rng.uniform(0.5, 2.0),
            wpm_mean=max(10, reference.wpm_mean * (1 - direction * shift * 0.5)),
            wpm_std=reference.wpm_std * self._rng.uniform(0.5, 2.0),
            error_rate=self._rng.uniform(0.01, 0.15),
            pause_probability=self._rng.uniform(0.02, 0.25),
            pause_duration_mean=self._rng.uniform(200, 1500),
            consistency_factor=self._rng.uniform(0.5, 2.5),
        )
