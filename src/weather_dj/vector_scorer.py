from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from weather_dj.mapper import AudioTargets
from weather_dj.weather_client import WeatherData

if TYPE_CHECKING:
    from weather_dj.spotify_client import TrackItem


_AUDIO_DIMENSION_LABELS = (
    ("somber", "bright"),
    ("calm", "high-energy"),
    ("electric", "acoustic"),
    ("ambient", "danceable"),
    ("vocal", "instrumental"),
    ("slow", "upbeat"),
)


@dataclass(frozen=True, slots=True)
class SonicIslandsModel:
    centroids_z: np.ndarray
    labels: np.ndarray
    island_names: tuple[str, ...]


class VectorScorer:
    """NumPy scoring for weather-conditioned spatial feedback and library similarity."""

    @staticmethod
    def build_audio_vector(track: TrackItem, features: Optional[dict[str, Any]]) -> np.ndarray:
        """Build [valence, energy, acousticness, danceability, instrumentalness, tempo_norm]."""
        if features and features.get("has_spotify_features"):
            valence = float(features.get("valence", 0.5))
            energy = float(features.get("energy", 0.5))
            acousticness = float(features.get("acousticness", 0.5))
            danceability = float(features.get("danceability", 0.5))
            instrumentalness = float(features.get("instrumentalness", 0.25))
            tempo = float(features.get("tempo", 110.0))
            tempo_norm = np.clip((tempo - 60.0) / 115.0, 0.0, 1.0)
        else:
            pop_norm = np.clip(track.popularity / 100.0, 0.0, 1.0)
            dur_norm = np.clip((track.duration_ms - 120_000) / 240_000, 0.0, 1.0)
            valence = energy = danceability = pop_norm
            acousticness = instrumentalness = dur_norm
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
        temp_norm = np.clip((weather.temperature_c + 10) / 45.0, 0.0, 1.0)
        cloud_norm = np.clip(weather.cloud_cover_pct / 100.0, 0.0, 1.0)
        precip_norm = np.clip(weather.precipitation_mm_h / 10.0, 0.0, 1.0)
        wind_norm = np.clip(weather.wind_speed_ms / 20.0, 0.0, 1.0)
        return np.array(
            [temp_norm, cloud_norm, precip_norm, wind_norm, 1.0 - cloud_norm],
            dtype=np.float64,
        )

    @staticmethod
    def standardize_library(
        library_matrix: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix = np.asarray(library_matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("library_matrix must be a non-empty (N, D) matrix")
        mean = np.mean(matrix, axis=0)
        std = np.maximum(np.std(matrix, axis=0), 1e-3)
        return (matrix - mean) / std, mean, std

    @staticmethod
    def fit_sonic_islands(
        X_z: np.ndarray, k: int, max_iter: int = 50, seed: int = 42
    ) -> Optional[SonicIslandsModel]:
        matrix = np.asarray(X_z, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] < 8 or matrix.shape[1] == 0:
            return None
        if not np.all(np.isfinite(matrix)):
            raise ValueError("X_z must contain only finite values")

        count = matrix.shape[0]
        clusters = min(max(1, int(k)), max(1, count // 4))
        rng = np.random.default_rng(seed)
        centroids = [matrix[int(rng.integers(count))].copy()]

        for _ in range(1, clusters):
            distances_sq = np.min(
                np.stack(
                    [np.sum((matrix - centroid) ** 2, axis=1) for centroid in centroids],
                    axis=1,
                ),
                axis=1,
            )
            total = float(np.sum(distances_sq))
            if total <= 0.0:
                next_index = next(
                    (i for i in range(count) if not any(np.array_equal(matrix[i], c) for c in centroids)),
                    0,
                )
            else:
                next_index = int(rng.choice(count, p=distances_sq / total))
            centroids.append(matrix[next_index].copy())

        centroid_matrix = np.stack(centroids)
        labels = np.zeros(count, dtype=np.int64)
        for _ in range(max(1, max_iter)):
            distances = np.sum((matrix[:, None, :] - centroid_matrix[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(distances, axis=1)
            new_centroids = centroid_matrix.copy()
            for cluster in range(clusters):
                members = matrix[new_labels == cluster]
                if len(members):
                    new_centroids[cluster] = np.mean(members, axis=0)
                else:
                    new_centroids[cluster] = matrix[int(np.argmax(np.min(distances, axis=1)))]
            converged = np.array_equal(new_labels, labels) and np.allclose(
                new_centroids, centroid_matrix
            )
            labels, centroid_matrix = new_labels, new_centroids
            if converged:
                break

        names_list: list[str] = []
        for island_index, centroid in enumerate(centroid_matrix):
            name = VectorScorer._island_name(centroid)
            if name in names_list:
                ordered_dimensions = np.argsort(-np.abs(centroid), kind="stable")
                descriptors = [
                    VectorScorer._dimension_label(centroid, int(dimension))
                    for dimension in ordered_dimensions
                ]
                for descriptor_count in range(3, len(descriptors) + 1):
                    name = " / ".join(descriptors[:descriptor_count])
                    if name not in names_list:
                        break
                if name in names_list:
                    name = f"{name} / island {island_index + 1}"
            names_list.append(name)
        names = tuple(names_list)
        return SonicIslandsModel(centroid_matrix, labels, names)

    @staticmethod
    def _island_name(centroid: np.ndarray) -> str:
        order = np.argsort(-np.abs(centroid), kind="stable")[:2]
        descriptors = [
            VectorScorer._dimension_label(centroid, int(dimension))
            for dimension in order
        ]
        return " / ".join(descriptors)

    @staticmethod
    def _dimension_label(centroid: np.ndarray, dimension: int) -> str:
        low, high = _AUDIO_DIMENSION_LABELS[dimension]
        return high if centroid[dimension] >= 0 else low

    @staticmethod
    def active_island(model: SonicIslandsModel, target_z: np.ndarray) -> int:
        distances = np.sum((model.centroids_z - target_z) ** 2, axis=1)
        return int(np.argmin(distances))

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
        resonance_events: Optional[list[dict[str, Any]]] = None,
        library_matrix: Optional[np.ndarray] = None,
        library_zscore_blend: float = 0.60,
        sonic_islands_model: Optional[SonicIslandsModel] = None,
        sonic_island_bonus: float = 0.10,
        candidate_island_labels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        candidates = np.asarray(candidate_matrix, dtype=np.float64)
        target = np.asarray(target_vector, dtype=np.float64)
        library = (
            candidates
            if library_matrix is None
            else np.asarray(library_matrix, dtype=np.float64)
        )
        _, mean, std = VectorScorer.standardize_library(library)
        candidates_z = (candidates - mean) / std
        target_z = (target - 0.5) / 0.22

        def cosine_rows(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
            denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
            denominator = np.maximum(denominator, 1e-9)
            return (matrix @ vector) / denominator

        raw_similarity = cosine_rows(candidates, target)
        z_similarity = cosine_rows(candidates_z, target_z)
        blend = float(np.clip(library_zscore_blend, 0.0, 1.0))
        similarity = (1.0 - blend) * raw_similarity + blend * z_similarity

        total_penalty = np.zeros_like(similarity)
        for event in skip_events:
            event_audio = np.asarray(event["audio_vector"], dtype=np.float64)
            event_weather = np.asarray(event["weather_vector"], dtype=np.float64)
            weather_reference = current_weather_vec
            if event_weather.shape == (5,) and current_weather_vec.shape == (10,):
                weather_reference = np.array(
                    [
                        np.clip((current_weather_vec[8] * 30.0 + 10.0) / 45.0, 0.0, 1.0),
                        current_weather_vec[6],
                        current_weather_vec[7] * 0.8,
                        0.5,
                        1.0 - current_weather_vec[6],
                    ],
                    dtype=np.float64,
                )
            if event_audio.shape != (candidates.shape[1],) or event_weather.shape != weather_reference.shape:
                continue
            age_hours = max(0.0, (now_epoch - float(event["skipped_at"])) / 3600.0)
            weight = float(event["initial_weight"]) * math.exp(
                -math.log(2) * age_hours / max(half_life_hours, 1e-9)
            )
            weather_dist_sq = float(np.sum((weather_reference - event_weather) ** 2))
            weather_gate = math.exp(-weather_dist_sq / (2 * weather_sigma**2))
            audio_dist_sq = np.sum((candidates - event_audio) ** 2, axis=1)
            total_penalty += (
                weight
                * weather_gate
                * np.exp(-audio_dist_sq / (2 * audio_sigma**2))
            )

        resonance_boost = np.zeros_like(similarity)
        for event in resonance_events or []:
            event_audio = np.asarray(event["audio_vector"], dtype=np.float64)
            event_weather = np.asarray(event["weather_vector"], dtype=np.float64)
            if event_audio.shape != (candidates.shape[1],) or event_weather.shape != current_weather_vec.shape:
                continue
            timestamp = float(event.get("recorded_at", event.get("resonated_at", now_epoch)))
            age_hours = max(0.0, (now_epoch - timestamp) / 3600.0)
            weight = float(event.get("current_weight", event["initial_weight"]))
            if "current_weight" not in event:
                weight *= math.exp(-math.log(2) * age_hours / max(half_life_hours, 1e-9))
            weather_dist_sq = float(np.sum((current_weather_vec - event_weather) ** 2))
            weather_gate = math.exp(-weather_dist_sq / (2 * weather_sigma**2))
            audio_dist_sq = np.sum((candidates - event_audio) ** 2, axis=1)
            resonance_boost += (
                weight
                * weather_gate
                * np.exp(-audio_dist_sq / (2 * audio_sigma**2))
            )
        resonance_boost = 0.60 * np.tanh(np.maximum(resonance_boost, 0.0) / 0.60)

        island_bonus = np.zeros_like(similarity)
        if sonic_islands_model is not None and sonic_island_bonus > 0.0:
            active = VectorScorer.active_island(sonic_islands_model, target_z)
            labels = (
                sonic_islands_model.labels
                if candidate_island_labels is None
                else np.asarray(candidate_island_labels)
            )
            if labels.shape == island_bonus.shape:
                island_bonus[labels == active] = sonic_island_bonus

        return similarity - total_penalty + resonance_boost + island_bonus
