from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Optional

import numpy as np

from weather_dj.mapper import AudioTargets
from weather_dj.spotify_client import TrackItem
from weather_dj.weather_client import WeatherData


class VectorScorer:
    """
    Pure NumPy-based scoring for candidate tracks using Gaussian kernel penalty zones
    for spatial skip learning.
    """

    @staticmethod
    def build_audio_vector(track: TrackItem, features: Optional[dict[str, Any]]) -> np.ndarray:
        """
        Build a normalized [0.0, 1.0] float64 vector:
        [valence, energy, acousticness, danceability, instrumentalness, tempo_norm]
        """
        if features and features.get("has_spotify_features"):
            valence = float(features.get("valence", 0.5))
            energy = float(features.get("energy", 0.5))
            acousticness = float(features.get("acousticness", 0.5))
            danceability = float(features.get("danceability", 0.5))
            instrumentalness = float(features.get("instrumentalness", 0.25))
            tempo = float(features.get("tempo", 110.0))
            tempo_norm = np.clip((tempo - 60.0) / 115.0, 0.0, 1.0)
        else:
            # Fallback deterministic metadata normalization
            # Higher popularity -> higher valence/energy/danceability (pop)
            # Longer duration -> higher instrumentalness/acousticness
            pop_norm = np.clip(track.popularity / 100.0, 0.0, 1.0)
            dur_norm = np.clip((track.duration_ms - 120_000) / 240_000, 0.0, 1.0)

            valence = pop_norm
            energy = pop_norm
            danceability = pop_norm
            acousticness = dur_norm
            instrumentalness = dur_norm
            tempo_norm = 0.5

        return np.array(
            [valence, energy, acousticness, danceability, instrumentalness, tempo_norm],
            dtype=np.float64,
        )

    @staticmethod
    def build_target_vector(targets: AudioTargets) -> np.ndarray:
        tempo_norm = np.clip((targets.tempo_bpm - 60.0) / 115.0, 0.0, 1.0)
        return np.array(
            [
                targets.valence,
                targets.energy,
                targets.acousticness,
                targets.danceability,
                targets.instrumentalness,
                tempo_norm,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def build_weather_state_vector(
        weather: WeatherData, now_utc: Optional[datetime] = None
    ) -> np.ndarray:
        """
        Normalized weather state vector:
        [temp_norm, cloud_norm, precip_norm, wind_norm, solar_norm]
        """
        # temp: -10 to 35 C -> 0 to 1
        temp_norm = np.clip((weather.temperature_c + 10) / 45.0, 0.0, 1.0)
        cloud_norm = np.clip(weather.cloud_cover_pct / 100.0, 0.0, 1.0)
        # precip: 0 to 10 mm/h -> 0 to 1
        precip_norm = np.clip(weather.precipitation_mm_h / 10.0, 0.0, 1.0)
        # wind: 0 to 20 m/s -> 0 to 1
        wind_norm = np.clip(weather.wind_speed_ms / 20.0, 0.0, 1.0)

        # solar: rough approximation based on time of day if we had sunrise/sunset,
        # but let's use cloud cover inverse for now as a placeholder for solar intensity.
        solar_norm = 1.0 - cloud_norm

        return np.array(
            [temp_norm, cloud_norm, precip_norm, wind_norm, solar_norm],
            dtype=np.float64,
        )

    @staticmethod
    def score_candidates(
        candidate_matrix: np.ndarray,
        target_vector: np.ndarray,
        current_weather_vec: np.ndarray,
        skip_events: list[dict[str, Any]],
        now_epoch: float,
        audio_sigma: float,
        weather_sigma: float,
        half_life_hours: float,
    ) -> np.ndarray:
        """
        Compute final scores for candidates:
        Similarity(targets) - sum(decayed_weight * weather_gate * audio_penalty)
        """
        # 1. Cosine similarity
        # (N, D) dot (D,) -> (N,)
        norm_candidates = np.linalg.norm(candidate_matrix, axis=1)
        norm_target = np.linalg.norm(target_vector)
        # Avoid division by zero
        norm_candidates[norm_candidates == 0] = 1e-9
        if norm_target == 0:
            norm_target = 1e-9

        cosine_sim = (candidate_matrix @ target_vector) / (norm_candidates * norm_target)

        # 2. Skip penalties
        total_penalty = np.zeros_like(cosine_sim)
        ln2 = math.log(2)

        for event in skip_events:
            t_k = event["skipped_at"]
            w_0 = event["initial_weight"]
            x_k = np.array(event["audio_vector"], dtype=np.float64)
            w_k_vec = np.array(event["weather_vector"], dtype=np.float64)

            # Time decay
            dt_hours = max(0.0, (now_epoch - t_k) / 3600.0)
            weight = w_0 * math.exp(-ln2 * dt_hours / half_life_hours)

            # Weather gating (Gaussian kernel)
            weather_dist_sq = np.sum((current_weather_vec - w_k_vec) ** 2)
            g_k = math.exp(-weather_dist_sq / (2 * (weather_sigma**2)))

            # Spatial audio penalty (Vectorized Gaussian kernel)
            # ||X - x_k||^2 across all N candidates
            audio_dist_sq = np.sum((candidate_matrix - x_k) ** 2, axis=1)
            p_k = weight * g_k * np.exp(-audio_dist_sq / (2 * (audio_sigma**2)))

            total_penalty += p_k

        return cosine_sim - total_penalty
