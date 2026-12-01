from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.request import urlopen
from unittest.mock import MagicMock, patch

import weather_dj.main as main_module
from weather_dj.config import AppConfig
from weather_dj.main import _start_http_server, _stop_http_server
from weather_dj.spotify_client import SpotifyClientError, SpotifyPlaybackClient


class HeadlessRuntimeTests(unittest.TestCase):
    def test_paas_port_disables_browser_by_default(self) -> None:
        required_env = {
            "OWM_API_KEY": "weather-key",
            "OWM_CITY": "London",
            "SPOTIFY_CLIENT_ID": "client-id",
            "SPOTIFY_CLIENT_SECRET": "client-secret",
            "SPOTIFY_REDIRECT_URI": "http://127.0.0.1:8888/callback",
            "PORT": "8080",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.touch()
            with patch.dict(os.environ, required_env, clear=True):
                config = AppConfig.from_env(env_file=env_file)

        self.assertEqual(config.http_port, 8080)
        self.assertFalse(config.spotify_open_browser)

    def test_false_browser_setting_accepts_common_values(self) -> None:
        required_env = {
            "OWM_API_KEY": "weather-key",
            "OWM_CITY": "London",
            "SPOTIFY_CLIENT_ID": "client-id",
            "SPOTIFY_CLIENT_SECRET": "client-secret",
            "SPOTIFY_REDIRECT_URI": "http://127.0.0.1:8888/callback",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.touch()
            for value in ("false", "0", "no"):
                with self.subTest(value=value), patch.dict(
                    os.environ,
                    {**required_env, "SPOTIFY_OPEN_BROWSER": value},
                    clear=True,
                ):
                    config = AppConfig.from_env(env_file=env_file)
                    self.assertFalse(config.spotify_open_browser)

    @patch("weather_dj.spotify_client.spotipy.Spotify")
    @patch("weather_dj.spotify_client.SpotifyOAuth")
    def test_refresh_token_seeds_auth_without_cache(
        self, spotify_oauth: MagicMock, spotify: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = str(Path(tmpdir) / "missing-token-cache")
            self.assertFalse(Path(cache_path).exists())
            auth_manager = MagicMock()
            auth_manager.cache_handler.get_cached_token.return_value = None
            spotify_oauth.return_value = auth_manager

            SpotifyPlaybackClient(
                "client-id",
                "client-secret",
                "http://127.0.0.1:8888/callback",
                cache_path=cache_path,
                open_browser=False,
                refresh_token="refresh-token",
            )

        spotify_oauth.assert_called_once()
        self.assertFalse(spotify_oauth.call_args.kwargs["open_browser"])
        auth_manager.refresh_access_token.assert_called_once_with("refresh-token")
        spotify.assert_called_once()

    @patch("weather_dj.spotify_client.spotipy.Spotify")
    @patch("weather_dj.spotify_client.SpotifyOAuth")
    def test_refresh_token_seeds_cache_without_access_token(
        self, spotify_oauth: MagicMock, _spotify: MagicMock
    ) -> None:
        auth_manager = MagicMock()
        auth_manager.cache_handler.get_cached_token.return_value = {
            "refresh_token": "cached-refresh-token"
        }
        spotify_oauth.return_value = auth_manager

        SpotifyPlaybackClient(
            "client-id",
            "client-secret",
            "http://127.0.0.1:8888/callback",
            open_browser=False,
            refresh_token="configured-refresh-token",
        )

        auth_manager.refresh_access_token.assert_called_once_with(
            "configured-refresh-token"
        )

    @patch("weather_dj.spotify_client.spotipy.Spotify")
    @patch("weather_dj.spotify_client.SpotifyOAuth")
    def test_headless_startup_requires_refresh_token_without_valid_cache(
        self, spotify_oauth: MagicMock, spotify: MagicMock
    ) -> None:
        auth_manager = MagicMock()
        auth_manager.cache_handler.get_cached_token.return_value = None
        auth_manager.validate_token.return_value = None
        spotify_oauth.return_value = auth_manager

        with self.assertRaisesRegex(
            SpotifyClientError,
            "SPOTIFY_REFRESH_TOKEN is required when SPOTIFY_OPEN_BROWSER=false",
        ):
            SpotifyPlaybackClient(
                "client-id",
                "client-secret",
                "http://127.0.0.1:8888/callback",
                open_browser=False,
            )

        auth_manager.validate_token.assert_called_once_with(None)
        spotify.assert_not_called()

    @patch("weather_dj.spotify_client.spotipy.Spotify")
    @patch("weather_dj.spotify_client.SpotifyOAuth")
    def test_refresh_failure_raises_clear_client_error(
        self, spotify_oauth: MagicMock, spotify: MagicMock
    ) -> None:
        auth_manager = MagicMock()
        auth_manager.cache_handler.get_cached_token.return_value = None
        auth_manager.refresh_access_token.side_effect = RuntimeError("request failed")
        spotify_oauth.return_value = auth_manager

        with self.assertRaisesRegex(
            SpotifyClientError,
            "Failed to refresh Spotify access token using SPOTIFY_REFRESH_TOKEN",
        ):
            SpotifyPlaybackClient(
                "client-id",
                "client-secret",
                "http://127.0.0.1:8888/callback",
                open_browser=False,
                refresh_token="refresh-token",
            )

        spotify.assert_not_called()

    @patch("weather_dj.spotify_client.spotipy.Spotify")
    @patch("weather_dj.spotify_client.SpotifyOAuth")
    def test_main_passes_headless_oauth_settings_and_seeds_token(
        self, spotify_oauth: MagicMock, _spotify: MagicMock
    ) -> None:
        required_env = {
            "OWM_API_KEY": "weather-key",
            "OWM_CITY": "London",
            "SPOTIFY_CLIENT_ID": "client-id",
            "SPOTIFY_CLIENT_SECRET": "client-secret",
            "SPOTIFY_REDIRECT_URI": "http://127.0.0.1:8888/callback",
            "SPOTIFY_OPEN_BROWSER": "false",
            "SPOTIFY_REFRESH_TOKEN": "test_refresh",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.touch()
            required_env["SPOTIFY_CACHE_PATH"] = str(Path(tmpdir) / "token-cache")
            required_env["LIBRARY_DB_PATH"] = str(Path(tmpdir) / "library.sqlite3")
            auth_manager = MagicMock()
            auth_manager.cache_handler.get_cached_token.return_value = None
            spotify_oauth.return_value = auth_manager

            with (
                patch.dict(os.environ, required_env, clear=True),
                patch.object(main_module, "LibraryCacheDB"),
                patch.object(main_module, "WeatherClient"),
                patch.object(main_module, "WeatherDJEngine") as engine_class,
                patch.object(
                    main_module,
                    "SpotifyPlaybackClient",
                    wraps=SpotifyPlaybackClient,
                ) as spotify_client_class,
                patch.object(main_module, "configure_logging"),
                patch.object(main_module.signal, "signal"),
            ):
                self.assertEqual(
                    main_module.main(["--env-file", str(env_file), "--once"]),
                    0,
                )

        self.assertFalse(spotify_oauth.call_args.kwargs["open_browser"])
        spotify_client_class.assert_called_once()
        self.assertEqual(
            spotify_client_class.call_args.kwargs["refresh_token"],
            "test_refresh",
        )
        auth_manager.refresh_access_token.assert_called_once_with("test_refresh")
        auth_manager._get_auth_response_local_server.assert_not_called()
        engine_class.return_value.run_cycle.assert_called_once()

    def test_health_server_serves_health_and_shuts_down(self) -> None:
        server, thread = _start_http_server(0)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/health"
            with urlopen(url, timeout=2) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    json.load(response),
                    {"status": "ok", "service": "spotiweather"},
                )
        finally:
            _stop_http_server(server, thread)

        self.assertFalse(thread.is_alive())
