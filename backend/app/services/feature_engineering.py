"""
Advanced Feature Engineering for Keystroke Dynamics.

Extracts 9 categories of features from raw keystroke events:
1. Dwell Time — key hold duration
2. Flight Time (Release→Press) — inter-key transition
3. Flight Time (Press→Press) — alternative transition metric
4. Digraph Latency — 2-key combination timings
5. Trigraph Latency — 3-key sequence timings
6. N-graph Embeddings — statistical summaries of N-key windows
7. Typing Speed Distribution — WPM over sliding windows
8. Variance & Consistency Metrics — standard deviation of all features
9. Pressure Proxy — dwell time distribution shape (kurtosis, skewness)

Each feature is justified by its contribution to unique user identification.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class KeyEvent:
    """Parsed keystroke event."""
    key: str
    event_type: str  # "keydown" or "keyup"
    timestamp: float  # milliseconds


@dataclass
class FeatureVector:
    """Extracted feature vector with metadata."""
    features: np.ndarray
    feature_names: List[str]
    quality_score: float
    keystroke_count: int
    raw_stats: Dict


class FeatureEngineer:
    """
    Production-grade keystroke feature extraction engine.
    
    Design Rationale:
    - Dwell time is the most individually distinctive feature (muscle memory).
    - Digraph latency is the most predictive single feature class for authentication.
    - Trigraph latency captures complex motor planning patterns unique to each typist.
    - N-graph embeddings provide a holistic rhythm fingerprint resistant to text variation.
    - Variance metrics differentiate consistent typists from variable ones.
    """

    # Features that outlier filtering should be applied to
    TIMING_FEATURES = ["dwell", "flight_rp", "flight_pp", "digraph", "trigraph"]

    # IQR multiplier for outlier detection
    IQR_MULTIPLIER = 1.5

    # Minimum keystrokes for reliable feature extraction
    MIN_KEYSTROKES = 10

    def __init__(self):
        self._feature_names: Optional[List[str]] = None

    def extract_features(self, events: List[Dict]) -> FeatureVector:
        """
        Extract complete feature vector from raw keystroke events.
        
        Args:
            events: List of {key, event_type, timestamp} dicts
            
        Returns:
            FeatureVector with all extracted features
        """
        parsed = self._parse_events(events)

        if len(parsed) < self.MIN_KEYSTROKES:
            raise ValueError(
                f"Insufficient keystrokes: {len(parsed)} < {self.MIN_KEYSTROKES}"
            )

        # Separate keydown/keyup events and pair them
        key_pairs = self._pair_key_events(parsed)
        corrections = self._count_corrections(parsed)

        # Extract all feature categories
        dwell_times = self._extract_dwell_times(key_pairs)
        flight_rp = self._extract_flight_times_release_press(key_pairs)
        flight_pp = self._extract_flight_times_press_press(key_pairs)
        digraph_latencies = self._extract_digraph_latencies(key_pairs)
        trigraph_latencies = self._extract_trigraph_latencies(key_pairs)
        ngraph_embeddings = self._extract_ngraph_embeddings(key_pairs, n=4)
        speed_dist = self._extract_typing_speed_distribution(key_pairs)
        pressure_proxy = self._extract_pressure_proxy(dwell_times)

        # Apply outlier filtering
        dwell_times = self._filter_outliers(dwell_times)
        flight_rp = self._filter_outliers(flight_rp)
        flight_pp = self._filter_outliers(flight_pp)

        # Compute statistical summaries for each feature category
        features = []
        names = []

        # 1. Dwell Time Statistics
        dwell_stats, dwell_names = self._compute_statistics(dwell_times, "dwell")
        features.extend(dwell_stats)
        names.extend(dwell_names)

        # 2. Flight Time (R→P) Statistics
        frp_stats, frp_names = self._compute_statistics(flight_rp, "flight_rp")
        features.extend(frp_stats)
        names.extend(frp_names)

        # 3. Flight Time (P→P) Statistics
        fpp_stats, fpp_names = self._compute_statistics(flight_pp, "flight_pp")
        features.extend(fpp_stats)
        names.extend(fpp_names)

        # 4. Digraph Latency Statistics
        di_stats, di_names = self._compute_statistics(digraph_latencies, "digraph")
        features.extend(di_stats)
        names.extend(di_names)

        # 5. Trigraph Latency Statistics
        tri_stats, tri_names = self._compute_statistics(trigraph_latencies, "trigraph")
        features.extend(tri_stats)
        names.extend(tri_names)

        # 6. N-graph Embeddings (already statistical)
        features.extend(ngraph_embeddings)
        names.extend([f"ngraph_{i}" for i in range(len(ngraph_embeddings))])

        # 7. Typing Speed Distribution
        features.extend(speed_dist)
        names.extend([
            "speed_mean_wpm", "speed_std_wpm", "speed_min_wpm",
            "speed_max_wpm", "speed_trend"
        ])

        # 8. Pressure Proxy
        features.extend(pressure_proxy)
        names.extend(["pressure_kurtosis", "pressure_skewness", "pressure_bimodality"])

        # 9. Correction rate (behavioral signal)
        total_keys = len([e for e in parsed if e.event_type == "keydown"])
        correction_rate = corrections / max(total_keys, 1)
        features.append(correction_rate)
        names.append("correction_rate")

        # Compute quality score
        quality = self._compute_quality_score(
            key_pairs, dwell_times, flight_rp, corrections
        )

        feature_array = np.array(features, dtype=np.float64)

        # Replace NaN/Inf with 0
        feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0)

        self._feature_names = names

        return FeatureVector(
            features=feature_array,
            feature_names=names,
            quality_score=quality,
            keystroke_count=len(key_pairs),
            raw_stats={
                "dwell_mean": float(np.mean(dwell_times)) if dwell_times else 0,
                "flight_mean": float(np.mean(flight_rp)) if flight_rp else 0,
                "corrections": corrections,
                "total_keys": total_keys,
            }
        )

    @property
    def feature_names(self) -> List[str]:
        """Return feature names from most recent extraction."""
        return self._feature_names or []

    @property
    def feature_count(self) -> int:
        """Expected feature vector dimensionality."""
        # 5 stat categories * 7 stats each + ngraph(8) + speed(5) + pressure(3) + correction(1)
        return 5 * 7 + 8 + 5 + 3 + 1

    def _parse_events(self, events: List[Dict]) -> List[KeyEvent]:
        """Parse raw event dicts into KeyEvent objects."""
        parsed = []
        for e in events:
            parsed.append(KeyEvent(
                key=e.get("key", ""),
                event_type=e.get("event_type", ""),
                timestamp=float(e.get("timestamp", 0))
            ))
        # Sort by timestamp
        parsed.sort(key=lambda x: x.timestamp)
        return parsed

    def _pair_key_events(self, events: List[KeyEvent]) -> List[Dict]:
        """
        Pair keydown/keyup events for each key press.
        Returns list of {key, press_time, release_time, dwell_time}.
        """
        pending_downs = {}  # key -> timestamp of most recent keydown
        pairs = []

        for event in events:
            if event.event_type == "keydown":
                pending_downs[event.key] = event.timestamp
            elif event.event_type == "keyup" and event.key in pending_downs:
                press_time = pending_downs.pop(event.key)
                dwell = event.timestamp - press_time
                if 0 < dwell < 2000:  # Filter impossible values
                    pairs.append({
                        "key": event.key,
                        "press_time": press_time,
                        "release_time": event.timestamp,
                        "dwell_time": dwell,
                    })

        return pairs

    def _count_corrections(self, events: List[KeyEvent]) -> int:
        """Count backspace/delete events as corrections."""
        correction_keys = {"Backspace", "Delete"}
        return sum(
            1 for e in events
            if e.event_type == "keydown" and e.key in correction_keys
        )

    def _extract_dwell_times(self, key_pairs: List[Dict]) -> List[float]:
        """Extract dwell times (key hold duration) from paired events."""
        return [p["dwell_time"] for p in key_pairs]

    def _extract_flight_times_release_press(self, key_pairs: List[Dict]) -> List[float]:
        """
        Extract Release→Press flight times.
        Time between releasing key N and pressing key N+1.
        Most commonly used flight time metric in literature.
        """
        flights = []
        for i in range(len(key_pairs) - 1):
            flight = key_pairs[i + 1]["press_time"] - key_pairs[i]["release_time"]
            if -500 < flight < 2000:  # Allow slight overlaps (negative = rollover typing)
                flights.append(flight)
        return flights

    def _extract_flight_times_press_press(self, key_pairs: List[Dict]) -> List[float]:
        """
        Extract Press→Press flight times.
        Time between pressing key N and pressing key N+1.
        Alternative metric that captures overall typing rhythm.
        """
        flights = []
        for i in range(len(key_pairs) - 1):
            flight = key_pairs[i + 1]["press_time"] - key_pairs[i]["press_time"]
            if 0 < flight < 3000:
                flights.append(flight)
        return flights

    def _extract_digraph_latencies(self, key_pairs: List[Dict]) -> List[float]:
        """
        Extract digraph (2-key combination) latencies.
        
        WHY THIS MATTERS: Digraphs are the most predictive single feature in
        keystroke dynamics literature. The timing between specific letter pairs
        (e.g., 'th', 'he', 'in') is highly individual because it depends on
        finger positioning, hand dominance, and learned motor patterns.
        """
        latencies = []
        for i in range(len(key_pairs) - 1):
            latency = key_pairs[i + 1]["press_time"] - key_pairs[i]["press_time"]
            if 0 < latency < 2000:
                latencies.append(latency)
        return latencies

    def _extract_trigraph_latencies(self, key_pairs: List[Dict]) -> List[float]:
        """
        Extract trigraph (3-key sequence) latencies.
        
        WHY THIS MATTERS: Trigraphs capture complex motor planning that digraphs
        miss. When typing 'the', the brain pre-plans the 'h' while pressing 't'
        AND pre-plans 'e' while pressing 'h'. This lookahead pattern is deeply
        individual and very hard to mimic.
        """
        latencies = []
        for i in range(len(key_pairs) - 2):
            latency = key_pairs[i + 2]["press_time"] - key_pairs[i]["press_time"]
            if 0 < latency < 4000:
                latencies.append(latency)
        return latencies

    def _extract_ngraph_embeddings(self, key_pairs: List[Dict], n: int = 4) -> List[float]:
        """
        Extract N-graph embeddings — statistical summaries of N-key sliding windows.
        
        WHY THIS MATTERS: N-graph embeddings provide a holistic rhythm fingerprint
        that is resistant to variation in specific text content. By computing
        statistics over windows of N consecutive keystrokes, we capture
        higher-order timing patterns that persist across different typed text.
        """
        if len(key_pairs) < n:
            return [0.0] * 8

        window_durations = []
        window_variances = []

        for i in range(len(key_pairs) - n + 1):
            window = key_pairs[i:i + n]
            duration = window[-1]["release_time"] - window[0]["press_time"]
            dwells = [p["dwell_time"] for p in window]

            if duration > 0:
                window_durations.append(duration)
                window_variances.append(np.std(dwells) if len(dwells) > 1 else 0)

        if not window_durations:
            return [0.0] * 8

        durations = np.array(window_durations)
        variances = np.array(window_variances)

        return [
            float(np.mean(durations)),
            float(np.std(durations)),
            float(np.median(durations)),
            float(np.percentile(durations, 25)),
            float(np.percentile(durations, 75)),
            float(np.mean(variances)),
            float(np.std(variances)),
            float(np.median(variances)),
        ]

    def _extract_typing_speed_distribution(self, key_pairs: List[Dict]) -> List[float]:
        """
        Extract typing speed distribution features.
        
        Computes WPM over sliding windows to capture speed consistency,
        acceleration, and deceleration patterns.
        """
        if len(key_pairs) < 5:
            return [0.0] * 5

        window_size = 5
        speeds = []

        for i in range(len(key_pairs) - window_size + 1):
            window = key_pairs[i:i + window_size]
            duration_sec = (window[-1]["release_time"] - window[0]["press_time"]) / 1000.0
            if duration_sec > 0:
                # Approximate WPM (5 chars per word)
                wpm = (window_size / 5.0) / (duration_sec / 60.0)
                if 0 < wpm < 300:  # Sanity check
                    speeds.append(wpm)

        if not speeds:
            return [0.0] * 5

        speeds_arr = np.array(speeds)
        # Trend: linear regression slope of speed over time
        if len(speeds_arr) > 1:
            x = np.arange(len(speeds_arr))
            trend = float(np.polyfit(x, speeds_arr, 1)[0])
        else:
            trend = 0.0

        return [
            float(np.mean(speeds_arr)),
            float(np.std(speeds_arr)),
            float(np.min(speeds_arr)),
            float(np.max(speeds_arr)),
            trend,
        ]

    def _extract_pressure_proxy(self, dwell_times: List[float]) -> List[float]:
        """
        Extract pressure proxy features from dwell time distribution.
        
        WHY THIS MATTERS: While web browsers can't measure actual key pressure,
        the distribution shape of dwell times serves as a proxy. Users who
        press keys firmly tend to have longer, more consistent dwell times.
        The kurtosis and skewness of this distribution is individually distinctive.
        """
        if len(dwell_times) < 4:
            return [0.0, 0.0, 0.0]

        from scipy import stats
        dwells = np.array(dwell_times)

        kurtosis = float(stats.kurtosis(dwells, fisher=True))
        skewness = float(stats.skew(dwells))

        # Bimodality coefficient: indicates if user has two distinct typing modes
        n = len(dwells)
        if n > 2:
            bimodality = (skewness ** 2 + 1) / (
                kurtosis + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
            )
        else:
            bimodality = 0.0

        return [kurtosis, skewness, bimodality]

    def _filter_outliers(self, values: List[float]) -> List[float]:
        """
        IQR-based outlier filtering.
        Removes extreme values caused by pauses, distractions, etc.
        """
        if len(values) < 4:
            return values

        arr = np.array(values)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        lower = q1 - self.IQR_MULTIPLIER * iqr
        upper = q3 + self.IQR_MULTIPLIER * iqr

        filtered = arr[(arr >= lower) & (arr <= upper)]
        return filtered.tolist() if len(filtered) >= 3 else values

    def _compute_statistics(
        self, values: List[float], prefix: str
    ) -> Tuple[List[float], List[str]]:
        """
        Compute 7 statistical features from a list of timing values.
        Returns (values, names).
        """
        if not values or len(values) < 2:
            stats_vals = [0.0] * 7
        else:
            arr = np.array(values)
            stats_vals = [
                float(np.mean(arr)),
                float(np.std(arr)),
                float(np.median(arr)),
                float(np.min(arr)),
                float(np.max(arr)),
                float(np.percentile(arr, 25)),
                float(np.percentile(arr, 75)),
            ]

        names = [
            f"{prefix}_mean", f"{prefix}_std", f"{prefix}_median",
            f"{prefix}_min", f"{prefix}_max", f"{prefix}_q25", f"{prefix}_q75",
        ]

        return stats_vals, names

    def _compute_quality_score(
        self,
        key_pairs: List[Dict],
        dwell_times: List[float],
        flight_times: List[float],
        corrections: int,
    ) -> float:
        """
        Compute a quality score (0-1) for the typing sample.
        Higher scores indicate more reliable feature extraction.
        """
        score = 1.0

        # Penalize too few keystrokes
        if len(key_pairs) < 20:
            score *= len(key_pairs) / 20.0

        # Penalize high correction rate
        correction_rate = corrections / max(len(key_pairs), 1)
        if correction_rate > 0.2:
            score *= 0.7

        # Penalize high variance (distracted typing)
        if dwell_times and len(dwell_times) > 3:
            cv = np.std(dwell_times) / max(np.mean(dwell_times), 1)
            if cv > 1.5:
                score *= 0.8

        # Penalize very slow typing (long pauses)
        if flight_times and len(flight_times) > 3:
            long_pauses = sum(1 for f in flight_times if f > 1000)
            if long_pauses > len(flight_times) * 0.3:
                score *= 0.7

        return max(0.1, min(1.0, score))
