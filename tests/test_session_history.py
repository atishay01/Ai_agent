"""Per-session conversation history (SQLite-backed)."""

from __future__ import annotations

import session_history as sh
from config import settings


def test_append_and_get_preserve_order() -> None:
    sh.append("s1", "User: hi")
    sh.append("s1", "Assistant: hello")
    assert sh.get("s1") == ["User: hi", "Assistant: hello"]


def test_sessions_are_isolated() -> None:
    sh.append("a", "User: one")
    sh.append("b", "User: two")
    assert sh.get("a") == ["User: one"]
    assert sh.get("b") == ["User: two"]


def test_unknown_session_is_empty() -> None:
    assert sh.get("never-seen") == []


def test_history_is_pruned_to_the_configured_turn_window(monkeypatch) -> None:
    monkeypatch.setattr(settings, "session_history_turns", 2)  # 4 entries
    for i in range(10):
        sh.append("s", f"line {i}")
    assert sh.get("s") == ["line 6", "line 7", "line 8", "line 9"]


def test_clear_removes_only_that_session() -> None:
    sh.append("x", "User: a")
    sh.append("y", "User: b")
    sh.clear("x")
    assert sh.get("x") == []
    assert sh.get("y") == ["User: b"]


def test_clear_all() -> None:
    sh.append("x", "a")
    sh.append("y", "b")
    sh.clear_all()
    assert sh.get("x") == [] and sh.get("y") == []
