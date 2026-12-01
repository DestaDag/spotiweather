from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from unittest.mock import MagicMock, patch

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine
from weather_dj.main import _start_http_server, _stop_http_server
from weather_dj.mapper import WeatherAudioMapper


class ControlServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spotify_client = MagicMock()
        self.weather_client = MagicMock()
        self.engine = WeatherDJEngine(
            config=SimpleNamespace(recent_history_limit=10),
            weather_client=self.weather_client,
            mapper=WeatherAudioMapper(),
            spotify_client=self.spotify_client,
        )
        self.server, self.thread = _start_http_server(
            0, engine=self.engine, control_token="mysecret"
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        _stop_http_server(self.server, self.thread)

    def _request(
        self,
        path: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ):
        request = Request(
            self.base_url + path,
            data=body,
            headers=headers or {},
            method=method,
        )
        try:
            return urlopen(request, timeout=2)
        except HTTPError as response:
            return response

    def test_health_is_unauthenticated_and_uses_parsed_path(self) -> None:
        for path in ("/", "/?probe=1", "/health", "/health?probe=1"):
            with self.subTest(path=path), self._request(path) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    json.load(response),
                    {"status": "ok", "service": "spotiweather"},
                )

    def test_control_without_token_is_unauthorized(self) -> None:
        with self._request("/control") as response:
            self.assertIn(response.status, {401, 403})

    def test_status_route_returns_engine_snapshot(self) -> None:
        with self._request("/status?token=mysecret") as response:
            snapshot = json.load(response)

        self.assertEqual(response.status, 200)
        self.assertEqual(snapshot["status"], "ACTIVE")
        self.assertFalse(snapshot["paused"])

    def test_control_query_token_renders_mobile_pause_and_resume_forms(self) -> None:
        with self._request("/control?token=mysecret") as response:
            page = response.read().decode("utf-8")

        self.assertEqual(response.status, 200)
        self.assertIn('<meta name="viewport"', page)
        self.assertIn('action="/pause"', page)
        self.assertIn('action="/resume"', page)
        self.assertEqual(page.count('name="token"'), 2)

    def test_pause_and_resume_accept_form_and_bearer_tokens(self) -> None:
        pause_body = urlencode({"token": "mysecret"}).encode("utf-8")
        with self._request(
            "/pause",
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            body=pause_body,
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertTrue(json.load(response)["paused"])
        self.assertTrue(self.engine.is_paused())

        with self._request(
            "/resume",
            method="POST",
            headers={
                "Authorization": "Bearer mysecret",
                "Accept": "application/json",
            },
            body=b"",
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertFalse(json.load(response)["paused"])
        self.assertFalse(self.engine.is_paused())

    def test_browser_post_redirects_back_to_control(self) -> None:
        body = urlencode({"token": "mysecret"}).encode("utf-8")
        request = Request(
            self.base_url + "/pause",
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )

        class NoRedirectHandler(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        try:
            response = build_opener(NoRedirectHandler).open(request, timeout=2)
        except HTTPError as error:
            response = error
        with response:
            self.assertEqual(response.status, 303)
            self.assertEqual(response.headers["Location"], "/control?token=mysecret")

    def test_unconfigured_token_forbids_all_control_routes(self) -> None:
        server, thread = _start_http_server(0, engine=self.engine)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            for path, method in (
                ("/control", "GET"),
                ("/status", "GET"),
                ("/pause", "POST"),
                ("/resume", "POST"),
            ):
                request = Request(
                    base_url + path,
                    data=b"",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    method=method,
                )
                with self.subTest(path=path):
                    try:
                        response = urlopen(request, timeout=2)
                    except HTTPError as error:
                        response = error
                    self.assertEqual(response.status, 403)
                    self.assertIn(
                        b"CONTROL_TOKEN is not configured",
                        response.read(),
                    )
        finally:
            _stop_http_server(server, thread)

    def test_paused_engine_and_skip_monitor_make_no_spotify_or_weather_calls(self) -> None:
        self.engine.set_paused(True)

        self.assertTrue(self.engine._resonance_monitor.is_paused())
        self.engine.run_cycle()
        self.engine._resonance_monitor._poll()

        self.spotify_client.get_playback_state.assert_not_called()
        self.weather_client.get_current_weather.assert_not_called()


class ControlTokenConfigTests(unittest.TestCase):
    def test_control_token_is_stripped_and_empty_value_becomes_none(self) -> None:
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
            with patch.dict(
                os.environ,
                {**required_env, "CONTROL_TOKEN": "  mysecret \t"},
                clear=True,
            ):
                config = AppConfig.from_env(env_file=env_file)
                self.assertEqual(config.control_token, "mysecret")
            with patch.dict(
                os.environ,
                {**required_env, "CONTROL_TOKEN": " \t "},
                clear=True,
            ):
                config = AppConfig.from_env(env_file=env_file)
                self.assertIsNone(config.control_token)

