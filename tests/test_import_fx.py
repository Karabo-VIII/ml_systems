"""``mlsys import-fx``: an imported hour equals what the fetcher writes for the same ticks, the
day-file and calendar rules, provenance, kept hours, and rejected day files."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import polars as pl
import pytest

from pipeline.cli import main
from pipeline.fetch_fx import decode_bi5, encode_bi5
from pipeline.import_fx import import_fx_ticks, import_manifest_path, store_day_path
from pipeline.io import atomic_write_parquet, file_sha256
from pipeline.paths import fx_hour_path

THU = date(2020, 3, 12)
HOUR = 3_600_000


def _day_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def _ticks(day: date, hour: int, n: int, seed: int, base: int, div: float):
    """Quotes as Dukascopy ships them: integers divided by the pair's price divisor."""
    rng = np.random.default_rng(seed)
    ms = np.sort(rng.integers(0, HOUR, n))
    bid_i = base + rng.integers(0, 50, n)
    ask_i = bid_i + rng.integers(1, 4, n)
    return _day_ms(day) + hour * HOUR + ms, bid_i / div, ask_i / div


def _store_day(store, pair: str, day: date, ts, bid, ask, *, histdata: bool = False) -> None:
    """A day file as the earlier system wrote it: a Dukascopy download carries the feed's
    volumes; its HistData.com import left them null."""
    path = store_day_path(store, pair, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(ts)
    vol = [None] * n if histdata else [1.5] * n
    pl.DataFrame({"timestamp": ts, "bid": bid, "ask": ask, "bid_volume": vol, "ask_volume": vol},
                 schema={"timestamp": pl.Int64, "bid": pl.Float64, "ask": pl.Float64,
                         "bid_volume": pl.Float64, "ask_volume": pl.Float64}).write_parquet(path)


@pytest.mark.parametrize("pair,base,div", [("EURUSD", 112000, 100000.0), ("USDJPY", 108000, 1000.0)])
def test_an_imported_hour_equals_the_decoder_output_for_the_same_ticks(tmp_path, pair, base, div):
    store, root = tmp_path / "store", tmp_path / "root"
    ts10, bid10, ask10 = _ticks(THU, 10, 400, 1, base, div)
    ts11, bid11, ask11 = _ticks(THU, 11, 300, 2, base, div)
    _store_day(store, pair, THU, np.r_[ts10, ts11], np.r_[bid10, bid11], np.r_[ask10, ask11])
    counts = import_fx_ticks(root, store, pair, THU, THU)
    assert (counts["hours_ticks"], counts["hours_empty"], counts["hours_left"]) == (2, 22, 0)
    hour_ms = _day_ms(THU) + 10 * HOUR
    shipped = encode_bi5(pl.DataFrame({"ts_ms": ts10, "bid": bid10, "ask": ask10}), hour_ms, div)
    assert pl.read_parquet(fx_hour_path(root, pair, THU, 10)).equals(decode_bi5(shipped, hour_ms, div))
    assert pl.read_parquet(fx_hour_path(root, pair, THU, 3)).is_empty()


def test_a_day_file_is_the_whole_day_and_days_without_one_follow_the_weekend_close(tmp_path):
    store, root = tmp_path / "store", tmp_path / "root"
    fri, sat, sun, mon = (date(2020, 3, 13 + i) for i in range(4))
    _store_day(store, "EURUSD", fri, *_ticks(fri, 10, 50, 3, 112000, 100000.0))
    counts = import_fx_ticks(root, store, "EURUSD", fri, mon)
    # Friday has a file: 1 hour with ticks and 23 empty hours. Saturday is closed all day; Sunday is
    # closed until 20:00 UTC and its last four hours, like all of Monday, are left for the fetch stage.
    assert counts["hours_ticks"] == 1 and counts["hours_empty"] == 23
    assert counts["hours_closed"] == 24 + 20 and counts["hours_left"] == 4 + 24
    assert fx_hour_path(root, "EURUSD", sat, 12).exists() and not fx_hour_path(root, "EURUSD", sun, 21).exists()
    assert not fx_hour_path(root, "EURUSD", mon, 10).exists()
    manifest = json.loads(import_manifest_path(root, "EURUSD").read_text())
    assert manifest["days"]["2020-03-13"]["sha256"] == file_sha256(store_day_path(store, "EURUSD", fri))
    assert manifest["days"]["2020-03-13"]["rows"] == 50
    assert manifest["days"]["2020-03-16"] == {"file": None, "hours": {"left": 24}}


def test_an_hour_already_in_bronze_is_kept_unless_forced(tmp_path):
    store, root = tmp_path / "store", tmp_path / "root"
    _store_day(store, "EURUSD", THU, *_ticks(THU, 10, 50, 4, 112000, 100000.0))
    fetched = fx_hour_path(root, "EURUSD", THU, 10)
    atomic_write_parquet(pl.DataFrame({"ts_ms": [_day_ms(THU) + 10 * HOUR], "bid": [1.1], "ask": [1.2],
                                       "mid": [1.15], "spread": [0.1]}), fetched, schema_name="fx_ticks_v1",
                         params={"fetched": True})
    before = file_sha256(fetched)
    assert import_fx_ticks(root, store, "EURUSD", THU, THU)["hours_kept"] == 1
    assert file_sha256(fetched) == before
    assert import_fx_ticks(root, store, "EURUSD", THU, THU, force=True)["hours_ticks"] == 1
    assert pl.read_parquet(fetched).height == 50


@pytest.mark.parametrize("defect,reason", [
    ("outside", "outside"), ("backwards", "backwards"), ("zero", "non-positive"),
])
def test_a_day_file_that_is_not_a_clean_record_of_its_day_is_rejected(tmp_path, defect, reason):
    store, root = tmp_path / "store", tmp_path / "root"
    ts, bid, ask = _ticks(THU, 10, 20, 5, 112000, 100000.0)
    if defect == "outside":
        ts = ts.copy()
        ts[-1] = _day_ms(THU) + 86_400_000
    elif defect == "backwards":
        ts = ts[::-1].copy()
    else:
        bid = bid.copy()
        bid[3] = 0.0
    _store_day(store, "EURUSD", THU, ts, bid, ask)
    counts = import_fx_ticks(root, store, "EURUSD", THU, THU)
    assert counts["rejected_days"] == 1 and counts["hours_left"] == 24 and counts["hours_ticks"] == 0
    assert reason in json.loads(import_manifest_path(root, "EURUSD").read_text())["days"]["2020-03-12"]["rejected"]


def test_a_histdata_day_is_refused_and_left_for_the_fetch_stage(tmp_path):
    """2020: the store's HistData.com days ran an hour late in European summer time."""
    store, root = tmp_path / "store", tmp_path / "root"
    _store_day(store, "EURUSD", THU, *_ticks(THU, 10, 20, 7, 112000, 100000.0), histdata=True)
    counts = import_fx_ticks(root, store, "EURUSD", THU, THU)
    assert counts["rejected_days"] == 1 and counts["hours_left"] == 24 and counts["hours_ticks"] == 0
    day = json.loads(import_manifest_path(root, "EURUSD").read_text())["days"]["2020-03-12"]
    assert day["source"] == "histdata" and "HistData" in day["rejected"]
    assert not fx_hour_path(root, "EURUSD", THU, 10).exists()


def test_the_import_fx_command_reports_hours_left_for_the_fetch_stage(tmp_path, capsys):
    store, root = tmp_path / "store", tmp_path / "root"
    _store_day(store, "EURUSD", THU, *_ticks(THU, 10, 20, 6, 112000, 100000.0))
    base = ["import-fx", "--from", str(store), "--assets", "EURUSD", "--data-root", str(root)]
    assert main(base + ["--start", "2020-03-12", "--end", "2020-03-12"]) == 0
    # Friday to Monday have no file: Friday 00-21 (22), Sunday 20-23 (4) and Monday (24) are left.
    assert main(base + ["--start", "2020-03-12", "--end", "2020-03-16"]) == 1
    assert "hours_closed=46 hours_kept=24 hours_left=50" in capsys.readouterr().out
    assert main(["import-fx", "--from", str(tmp_path / "nowhere"), "--assets", "EURUSD",
                 "--start", "2020-03-12", "--end", "2020-03-12"]) == 2
