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


def test_european_summer_time_follows_frankfurt():
    from zoneinfo import ZoneInfo

    from pipeline.import_fx import european_summer_time
    ts = np.arange(_day_ms(date(2019, 1, 1)), _day_ms(date(2022, 1, 1)), 30 * 60_000, dtype=np.int64)
    berlin = ZoneInfo("Europe/Berlin")
    want = np.array([datetime.fromtimestamp(t / 1000, tz=timezone.utc).astimezone(berlin).utcoffset().total_seconds() == 7200
                     for t in ts.tolist()])
    assert np.array_equal(european_summer_time(ts), want)


def test_the_clock_fix_moves_histdata_summer_ticks_back_one_hour(tmp_path):
    """A summer HistData day stores 12:xx as 13:xx, and this day's 23:xx as the next day's 00:xx."""
    store, root = tmp_path / "store", tmp_path / "root"
    wed, thu = date(2020, 6, 17), date(2020, 6, 18)
    t12, b12, a12 = _ticks(wed, 12, 40, 8, 112000, 100000.0)
    t23, b23, a23 = _ticks(wed, 23, 30, 9, 112000, 100000.0)
    t10, b10, a10 = _ticks(thu, 10, 20, 10, 112000, 100000.0)
    _store_day(store, "EURUSD", wed, t12 + HOUR, b12, a12, histdata=True)
    _store_day(store, "EURUSD", thu, np.r_[t23, t10] + HOUR, np.r_[b23, b10], np.r_[a23, a10], histdata=True)
    assert import_fx_ticks(root, store, "EURUSD", wed, wed)["rejected_days"] == 1  # not without the flag
    counts = import_fx_ticks(root, store, "EURUSD", wed, wed, force=True, histdata_clock_fix=True)
    # The other 22 hours of a Wednesday are open and have no tick: a HistData day does not vouch
    # for them, so they are left for the fetch stage.
    assert (counts["hours_ticks"], counts["hours_empty"], counts["hours_left"]) == (2, 0, 22)
    for h, (ts, bid, ask) in ((12, (t12, b12, a12)), (23, (t23, b23, a23))):
        hour_ms = _day_ms(wed) + h * HOUR
        shipped = encode_bi5(pl.DataFrame({"ts_ms": ts, "bid": bid, "ask": ask}), hour_ms, 100000.0)
        assert pl.read_parquet(fx_hour_path(root, "EURUSD", wed, h)).equals(decode_bi5(shipped, hour_ms, 100000.0))
    assert not fx_hour_path(root, "EURUSD", wed, 13).exists()
    day = json.loads(import_manifest_path(root, "EURUSD").read_text())["days"]["2020-06-17"]
    assert day["clock_fix"] and day["next_file"]["source"] == "histdata" and day["rows"] == 70


def test_a_cut_short_histdata_day_leaves_its_open_hours_and_writes_closed_ones(tmp_path):
    """2020: the store's month-start days stop at 04:59. Hours after the cut are left for the fetch
    stage; a Friday after the New York close and Christmas Day are written empty."""
    store, root = tmp_path / "store", tmp_path / "root"
    dec1, fri, xmas = date(2020, 12, 1), date(2020, 11, 13), date(2020, 12, 25)
    cut = [_ticks(dec1, h, 10, 20 + h, 112000, 100000.0) for h in range(5)]
    _store_day(store, "EURUSD", dec1, *(np.concatenate([c[i] for c in cut]) for i in range(3)), histdata=True)
    _store_day(store, "EURUSD", fri, *_ticks(fri, 21, 10, 30, 112000, 100000.0), histdata=True)  # last hour before 17:00 New York
    _store_day(store, "EURUSD", xmas, *_ticks(xmas, 12, 5, 31, 112000, 100000.0), histdata=True)
    c = import_fx_ticks(root, store, "EURUSD", dec1, dec1, histdata_clock_fix=True)
    assert (c["hours_ticks"], c["hours_empty"], c["hours_left"]) == (5, 0, 19)
    c = import_fx_ticks(root, store, "EURUSD", fri, fri, histdata_clock_fix=True)
    assert (c["hours_ticks"], c["hours_left"]) == (1, 21) and c["hours_empty"] == 2  # 22:00 and 23:00 UTC are after the close
    assert pl.read_parquet(fx_hour_path(root, "EURUSD", fri, 23)).is_empty()
    c = import_fx_ticks(root, store, "EURUSD", xmas, xmas, histdata_clock_fix=True)
    # The holiday is the New York date: 00:00-04:59 UTC is still Christmas Eve evening there, an
    # open session, so those five hours are left; 05:00-23:59 UTC is Christmas Day and written empty.
    assert (c["hours_ticks"], c["hours_empty"], c["hours_left"]) == (1, 18, 5)


def test_a_forced_reimport_removes_empty_hours_the_store_cannot_vouch_for(tmp_path):
    """An earlier import wrote the cut-off hours of a month-start day as empty. A forced re-import
    removes them (so the fetch stage asks Dukascopy) but never an hour that holds ticks."""
    store, root = tmp_path / "store", tmp_path / "root"
    dec1 = date(2020, 12, 1)
    _store_day(store, "EURUSD", dec1, *_ticks(dec1, 2, 10, 40, 112000, 100000.0), histdata=True)
    wrong = fx_hour_path(root, "EURUSD", dec1, 10)
    atomic_write_parquet(pl.DataFrame(schema={"ts_ms": pl.Int64, "bid": pl.Float64, "ask": pl.Float64,
                                              "mid": pl.Float64, "spread": pl.Float64}),
                         wrong, schema_name="fx_ticks_v1", params={"empty": True})
    fetched = fx_hour_path(root, "EURUSD", dec1, 11)
    atomic_write_parquet(pl.DataFrame({"ts_ms": [_day_ms(dec1) + 11 * HOUR + 5], "bid": [1.1], "ask": [1.2],
                                       "mid": [1.15], "spread": [0.1]}), fetched, schema_name="fx_ticks_v1",
                         params={"fetched": True})
    c = import_fx_ticks(root, store, "EURUSD", dec1, dec1, force=True, histdata_clock_fix=True)
    assert not wrong.exists() and not wrong.with_name(wrong.name + ".sha256").exists()
    assert pl.read_parquet(fetched).height == 1  # real ticks are never removed
    assert (c["hours_removed"], c["hours_kept"], c["hours_ticks"], c["hours_left"]) == (1, 1, 1, 22)


def test_the_clock_fix_leaves_winter_days_and_dukascopy_days_alone(tmp_path):
    store, root = tmp_path / "store", tmp_path / "root"
    jan, jun = date(2020, 1, 15), date(2020, 6, 17)
    winter = _ticks(jan, 10, 30, 11, 112000, 100000.0)
    summer_dukascopy = _ticks(jun, 10, 30, 12, 112000, 100000.0)
    _store_day(store, "EURUSD", jan, *winter, histdata=True)
    _store_day(store, "EURUSD", jun, *summer_dukascopy)
    import_fx_ticks(root, store, "EURUSD", jan, jan, histdata_clock_fix=True)
    import_fx_ticks(root, store, "EURUSD", jun, jun, histdata_clock_fix=True)
    assert pl.read_parquet(fx_hour_path(root, "EURUSD", jan, 10))["ts_ms"].to_list() == winter[0].tolist()
    assert pl.read_parquet(fx_hour_path(root, "EURUSD", jun, 10))["ts_ms"].to_list() == summer_dukascopy[0].tolist()
    days = json.loads(import_manifest_path(root, "EURUSD").read_text())["days"]
    assert "clock_fix" in days["2020-01-15"] and "clock_fix" not in days["2020-06-17"]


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
