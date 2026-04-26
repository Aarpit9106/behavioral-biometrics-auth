"""
Input validation utilities.
"""

from typing import List, Dict
import re

from app.config import settings


def validate_keystroke_events(events: List[Dict]) -> tuple[bool, str]:
    """
    Validate keystroke events for integrity and basic sanity.
    
    Returns:
        (is_valid, error_message)
    """
    if not events:
        return False, "No events provided"

    if len(events) < 10:
        return False, f"Too few events: {len(events)} < 10"

    # Check for required fields
    required_fields = {"key", "event_type", "timestamp"}
    for i, event in enumerate(events):
        missing = required_fields - set(event.keys())
        if missing:
            return False, f"Event {i} missing fields: {missing}"

        if event["event_type"] not in ("keydown", "keyup"):
            return False, f"Event {i}: invalid event_type '{event['event_type']}'"

        if not isinstance(event["timestamp"], (int, float)):
            return False, f"Event {i}: timestamp must be numeric"

    # Check timestamps are monotonically increasing (with tolerance)
    timestamps = [e["timestamp"] for e in events]
    for i in range(1, len(timestamps)):
        if timestamps[i] < timestamps[i - 1] - 1:  # 1ms tolerance
            return False, f"Timestamps not monotonic at event {i}"

    # Check for suspicious patterns (bot detection)
    keydowns = [e for e in events if e["event_type"] == "keydown"]
    if len(keydowns) > 2:
        intervals = []
        for i in range(1, len(keydowns)):
            intervals.append(keydowns[i]["timestamp"] - keydowns[i - 1]["timestamp"])
        
        if intervals:
            import numpy as np
            std = np.std(intervals)
            mean = np.mean(intervals)
            # Coefficient of variation < 0.05 is suspiciously consistent (bot)
            if mean > 0 and std / mean < 0.05 and len(intervals) > 10:
                return False, "Suspicious typing pattern: too consistent (possible bot)"

    return True, ""


def validate_phrase_match(events: List[Dict], expected_phrase: str, threshold: float = 0.6) -> bool:
    """
    Check if the typed text roughly matches the expected phrase.
    Uses a relaxed matching since corrections (backspace) may alter the sequence.
    """
    keydowns = [e for e in events if e["event_type"] == "keydown"]
    typed_chars = []

    for event in keydowns:
        key = event["key"]
        if key == "Backspace" and typed_chars:
            typed_chars.pop()
        elif len(key) == 1:  # Single character keys
            typed_chars.append(key)

    typed_text = "".join(typed_chars).lower()
    expected_lower = expected_phrase.lower()

    # Compute simple similarity (character overlap ratio)
    if not expected_lower:
        return True

    common = sum(1 for c in typed_text if c in expected_lower)
    similarity = common / len(expected_lower) if expected_lower else 0

    return similarity >= threshold
