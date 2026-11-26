"""The second-pass analysis: the combined p, the scaled settings, and the
layer index, which must name exactly the specs the runner evaluates."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from pipeline.paths import repo_root
from strategy import explore, surface
from strategy import spec as sp
from strategy.census import load_declaration


def test_fisher_combines_two_p_values():
    assert explore.fisher(1.0, 1.0) == pytest.approx(1.0)
    assert explore.fisher(0.05, 0.05) == pytest.approx(0.0025 * (1.0 - np.log(0.0025)), rel=1e-12)
    assert explore.fisher(0.05, 0.20) == pytest.approx(0.01 * (1.0 - np.log(0.01)), rel=1e-12)
    assert explore.fisher(0.0001, 0.9) < explore.fisher(0.03, 0.03) < explore.fisher(0.2, 0.2)
    assert explore.fisher(0.001, 0.9) == pytest.approx(explore.fisher(0.03, 0.03))      # only the product matters
    assert np.isnan(explore.fisher(float("nan"), 0.1))
    # by luck alone the combined p is uniform: about 1% of pairs fall at or below 0.01
    rng = np.random.default_rng(0)
    p = np.array([explore.fisher(a, b) for a, b in rng.random((20000, 2))])
    assert (p <= 0.01).mean() == pytest.approx(0.01, abs=0.003)


def test_lengths_scale_and_thresholds_do_not():
    assert surface.scale_params({"fast": 10, "slow": 50}, 0.5) == {"fast": 5, "slow": 25}
    assert surface.scale_params({"n": 14, "hi": 55.0, "lo": 45.0}, 2) == {"n": 28, "hi": 55.0, "lo": 45.0}
    assert surface.scale_params({"k": 3}, 0.5) == {"k": 2}                       # never below 2
    assert surface.scale_params({"mean_hold": 24, "seed": 20201125}, 4) == {"mean_hold": 96, "seed": 20201125}
    assert surface.scale_params({"step": 0.02, "max_step": 0.2}, 3) == {"step": 0.02, "max_step": 0.2}


def test_the_layer_index_names_exactly_what_the_runner_evaluates():
    decl, _ = load_declaration(repo_root() / explore.LAYERS)
    ids = {s.id for s in surface.specs_of(decl)}
    idx = explore.layer_index(decl)
    assert idx.height == 79 * 6 * 10                                             # 78 rules and buy and hold, 6 timeframes, 10 variants
    for col in ("base", "spec", "ref"):
        assert set(idx[col].to_list()) <= ids, col
    assert set(idx.filter(pl.col("placebo").is_not_null())["placebo"].to_list()) <= ids
    gated = idx.filter(pl.col("gated"))
    assert gated.height == 79 * 6 * 6 and gated["placebo"].null_count() == 0
    assert (gated["ref"] != gated["base"]).all() and gated["ref"].str.contains("~open").all()
    plain = idx.filter(~pl.col("gated"))
    assert (plain["ref"] == plain["base"]).all() and plain["placebo"].null_count() == plain.height
    # a gate with a trailing stop keeps the stop in its base, so the comparison isolates the gate
    row = idx.filter((pl.col("variant") == "btc_trail") & (pl.col("base") == "roc(20)|time_4h")).row(0, named=True)
    assert row["ref"] == "roc(20)|time_4h|gate[BTCUSDT:price_sma(50)@1d~open]|exit[trail_atr(14,3)]"
    assert row["placebo"] == "roc(20)|time_4h|gate[BTCUSDT:price_sma(50)@1d~roll(0.5,in-period)]|exit[trail_atr(14,3)]"
    # nothing analysis-only can reach a book
    by_id = {s.id: s for s in surface.specs_of(decl)}
    assert by_id[row["ref"]].analysis_only and by_id[row["placebo"]].analysis_only and not by_id[row["spec"]].analysis_only


def test_the_settings_grid_and_the_sealed_declarations_name_the_same_cells():
    decl, _ = load_declaration(repo_root() / explore.PERM)
    grid = surface.specs_of(decl, {"grid"})
    assert len(grid) == 3036 and not any(s.layered for s in grid)
    assert len({s.id for s in grid}) == len(grid)
    assert {s.cadence for s in grid} == set(decl["cadences"])
    assert sp.bare("sma_cross", {"fast": 10, "slow": 50}, "time_15m").id in {s.id for s in grid}
    sealed = repo_root() / explore.SEALED["perm"]
    if sealed.is_file():
        sdecl, _ = load_declaration(sealed)
        assert [s.id for s in surface.specs_of(sdecl)] == [s.id for s in grid]
        assert sdecl["periods"]["y2022"][0] == "2022-01-15" and sdecl["sealed_periods"] == ["y2022"]
