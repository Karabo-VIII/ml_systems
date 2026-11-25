"""Ranking, freeze and verdict: the statistics and the full path on made-up data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from strategy import census, rank
from tests.test_census import DECLARATION, context


def test_spearman_and_bh():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isclose(rank.spearman(a, a ** 3), 1.0)
    assert np.isclose(rank.spearman(a, -a), -1.0)
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.6, 0.9, np.nan])
    assert rank.bh_fdr(p, 0.10).tolist() == [True, True, True, True, False, False, False]
    assert not rank.bh_fdr(np.array([0.2, 0.5, 0.9]), 0.10).any()


def test_pbo_is_high_for_noise_and_zero_for_a_real_winner():
    g = np.random.default_rng(0)
    draws = [rank.pbo(g.normal(0, 1, (8, 200))) for _ in range(40)]
    assert draws[0]["splits"] == 70
    assert 0.4 < np.mean([d["pbo"] for d in draws]) < 0.6, "pure noise should overfit about half the time"
    noise = g.normal(0, 1, (8, 200))
    real = noise.copy()
    real[:, 17] += 5.0
    assert rank.pbo(real)["pbo"] == 0.0


def _census(tmp: Path, decl: dict, sha: str, mode: str, freeze_sha: str | None) -> None:
    ctx = context()
    tables = {"cells": [], "strategies": [], "months": [], "daily": []}
    picks = [("sma_cross", {"fast": 10, "slow": 50}), ("donchian", {"entry": 20, "exit": 10}),
             ("rsi_revert", {"n": 14, "lo": 30.0, "hi": 70.0, "mid": 50.0}),
             ("dow_weekday", {}), ("coin_flip", {"mean_hold": 24, "seed": 1})]
    for name, params in picks:
        res = census.run_strategy(ctx, decl, mode, "time_1h", name, params, census.setting_label(name, params), "crypto")
        for k in tables:
            tables[k].extend(res[k])
    d = tmp / "runs" / "strategy" / decl["id"] / "crypto" / mode
    d.mkdir(parents=True)
    for k, name in (("cells", "cells"), ("strategies", "strategies"), ("months", "months"), ("daily", "book_daily")):
        pl.DataFrame(tables[k], infer_schema_length=None).write_parquet(d / f"{name}.parquet")
    (d / "meta.json").write_text(json.dumps({
        "declaration": "config/strategy_static_2020.yaml", "declaration_sha256": sha, "git_commit": "0" * 40, "inputs_sha256": "1" * 64, "finished_utc": "x",
        "n_strategies": len(picks), "effective_instruments": 6.0, "freeze_sha256": freeze_sha}))


def test_freeze_then_verdict_then_report(tmp_path, monkeypatch):
    decl, sha = census.load_declaration(DECLARATION)
    monkeypatch.setattr(rank, "repo_root", lambda: tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "docs").mkdir()

    _census(tmp_path, decl, sha, "discovery", None)
    assert rank.freeze(DECLARATION, "crypto", "runs/strategy") == 0
    fz_file = rank.freeze_path(decl, "crypto")
    fz, fz_sha, _ = rank.load_freeze(decl, "crypto")
    assert fz["counts"]["strategies"] == 5 and fz["counts"]["eligible"] == 5
    assert fz_sha == hashlib.sha256(fz_file.read_bytes()).hexdigest()
    # noise prices: a made-up random walk has no edge, so little should pass, and never a control
    assert fz["counts"]["controls_passed"] == 0
    assert [x["rank"] for x in fz["frozen"]] == list(range(1, len(fz["frozen"]) + 1))

    _census(tmp_path, decl, sha, "reveal", fz_sha)
    t = rank.verdict_tables(decl, "crypto", "runs/strategy")
    assert t["base"]["eligible"] == 5 and t["base"]["validated"] <= t["base"]["frozen"]
    assert set(t["w"].columns) >= {"book_wealth_sealed", "p_pooled_sealed", "validated", "book_wealth_c3"}

    assert rank.report([DECLARATION], "runs/strategy") == 0
    text = (tmp_path / "docs" / "STRATEGY_STATIC_2020.md").read_text(encoding="utf-8")
    for heading in ("### Headline", "### By timeframe", "### The validated strategies", "### Controls",
                    "### How much of this could be luck", "### The same list on a contiguous split", "### Books of several strategies"):
        assert heading in text


def test_pass_marks_need_every_mark():
    decl, _ = census.load_declaration(DECLARATION)
    base = {"strategy": "s", "eligible": True, "trades_disc": 100, "book_wealth_find": 1.2, "book_wealth_confirm": 1.1,
            "p_pooled_disc": 0.01, "breadth_disc": 0.8, "months_positive_disc": 6}
    ok = rank.apply_pass_marks(pl.DataFrame([base]), decl)
    assert ok["passed"][0]
    for field, bad in (("book_wealth_confirm", 0.99), ("p_pooled_disc", 0.06), ("breadth_disc", 0.5),
                       ("months_positive_disc", 4), ("trades_disc", 5), ("eligible", False)):
        assert not rank.apply_pass_marks(pl.DataFrame([{**base, field: bad}]), decl)["passed"][0], field
