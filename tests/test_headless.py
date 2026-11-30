from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.request import urlopen
from unittest.mock import MagicMock, patch

from weather_dj.config import AppConfig
from weather_dj.main import _start_http_server, _stop_http_server
from weather_dj.spotify_client import SpotifyPlaybackClient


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
