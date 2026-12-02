"""The Streamlit UI must authenticate to the API when a key is configured."""

from __future__ import annotations

import importlib

app = importlib.import_module("app")


def test_headers_empty_without_api_key(monkeypatch) -> None:
    monkeypatch.setattr(app, "API_KEY", "")
    assert app._api_headers() == {}


def test_headers_carry_api_key(monkeypatch) -> None:
    monkeypatch.setattr(app, "API_KEY", "secret-abc")
    assert app._api_headers() == {"X-API-Key": "secret-abc"}
