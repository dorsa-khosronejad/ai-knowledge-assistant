import dataclasses

import pytest

from app.services import usage


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    monkeypatch.setattr(usage, "settings", dataclasses.replace(usage.settings, data_dir=tmp_path))


def test_empty_stats():
    s = usage.stats()
    assert s["total_queries"] == 0
    assert s["satisfaction"] is None
    assert s["refusal_rate"] == 0.0
    assert len(s["per_day"]) == 14 and all(d["count"] == 0 for d in s["per_day"])


def test_log_feedback_and_stats():
    a = usage.log_query("q1", "answer", True, 0.5, 1200, [])
    b = usage.log_query("q2", "I couldn't find this", False, 0.05, 800, [])
    c = usage.log_query("q3", "answer", True, 0.4, 1000, [])
    assert usage.set_feedback(a, 1) is True
    assert usage.set_feedback(c, -1, "wrong page") is True

    s = usage.stats()
    assert s["total_queries"] == 3
    assert s["answered"] == 2 and s["refused"] == 1
    assert s["refusal_rate"] == pytest.approx(1 / 3)
    assert s["avg_latency_ms"] == 1000
    assert (s["rated"], s["thumbs_up"], s["thumbs_down"]) == (2, 1, 1)
    assert s["satisfaction"] == pytest.approx(0.5)
    assert s["per_day"][-1]["count"] == 3  # all logged today
    assert [d["question"] for d in s["downvoted"]] == ["q3"]
    assert b > a


def test_feedback_for_unknown_query_returns_false():
    assert usage.set_feedback(999, 1) is False
