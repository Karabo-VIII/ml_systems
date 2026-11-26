"""Tests for the review package: move finder, move scoring, horizon profile, and the isolation rule
(nothing under strategy/ may import review, because the move finder looks ahead by design)."""
import ast
from pathlib import Path

import numpy as np
import pytest

from review import dissect, horizon, moves


def _bars(close, spread=0.01):
    c = np.asarray(close, float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + spread)
    l = np.minimum(o, c) * (1 - spread)
    ts = (np.arange(c.size) + 1) * 3_600_000
    return {"open": o, "high": h, "low": l, "close": c, "ts_ms": ts, "ts_open_ms": ts - 3_600_000}


def test_atr_matches_strategy_indicators():
    ind = pytest.importorskip("strategy.indicators")
    rng = np.random.default_rng(1)
    b = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    assert np.allclose(moves.atr(b["high"], b["low"], b["close"]), ind.atr(b["high"], b["low"], b["close"], 22), equal_nan=True)


def test_zigzag_finds_a_clean_rise_and_fall():
    up = np.linspace(100, 200, 120)
    dn = np.linspace(200, 120, 80)[1:]
    b = _bars(np.r_[np.full(40, 100.0), up, dn, np.full(30, 120.0)], spread=0.002)
    L = moves.legs(b)
    big = [x for x in L if x["label"] != "chop"]
    assert [x["label"] for x in big][:2] == ["up", "down"]
    assert abs(big[0]["c1"] - 200) < 1e-9 and big[0]["move"] > 0.9


def test_score_vectorised_equals_loop():
    rng = np.random.default_rng(7)
    b = _bars(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, 3000))))
    L = moves.legs(b)
    held = (rng.random(3000) < 0.3).astype(float)
    held = np.repeat(held[::10], 10)[:3000]
    net = np.r_[0.0, b["close"][1:] / b["open"][1:] - 1.0] * held - 0.0012 * np.abs(np.diff(held, prepend=0.0))
    R = dissect.score(b, held, net, L, 0.0012)
    A = dissect.score_arrays(b, held, net, L, 0.0012)
    for k in ("move", "result", "part", "cost", "losers", "losers_sum"):
        assert np.allclose([r[k] for r in R], A[k])
    ups = [i for i, r in enumerate(R) if r["label"] == "up"]
    for k in ("lag", "left"):
        assert np.allclose([R[i][k] for i in ups], A[k][ups], equal_nan=True)


def test_score_full_participation_captures_the_move_before_costs():
    b = _bars(np.r_[np.full(30, 100.0), np.linspace(100, 300, 200), np.linspace(300, 150, 100)[1:]], spread=0.001)
    L = [x for x in moves.legs(b) if x["label"] == "up"]
    held = np.ones(b["close"].size)
    net = np.r_[0.0, b["close"][1:] / b["close"][:-1] - 1.0]
    A = dissect.score_arrays(b, held, net, L, 0.0)
    assert np.allclose(A["result"], A["move"]) and np.allclose(A["part"], 1.0) and np.allclose(A["lag"], 0.0)


def test_horizon_profile_money_hold_weights_by_gain():
    hours = np.array([1, 1, 1, 1, 200.0])
    net = np.array([-0.01, -0.01, 0.01, 0.01, 0.50])
    p = horizon.profile(hours, net)
    assert p["typical_hold_h"] == 1 and p["money_hold_h"] == 200 and p["class"] == "over 7d"
    assert p["top_tenth_share"] == pytest.approx(0.50 / 0.52)


def test_strategy_never_imports_review():
    root = Path(__file__).resolve().parents[1] / "strategy"
    if not root.is_dir():
        pytest.skip("strategy/ not beside review/")
    for f in root.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n == "review" or n.startswith("review.") for n in names), f"{f} imports review"
