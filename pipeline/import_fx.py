"""Import Dukascopy FX ticks from a local store of daily files into FX bronze.

``mlsys import-fx --from DIR`` reads ``DIR/<PAIR>/ticks/<pair>_ticks_<YYYY-MM-DD>.parquet``: one
file per UTC day, columns ``timestamp`` (Unix ms), ``bid``, ``ask``, ``bid_volume`` and
``ask_volume``, the layout of the earlier FX system's store. It writes the pipeline's hourly
bronze, ``bronze/fx_ticks/<PAIR>/<YYYY-MM-DD>/<HH>.parquet``, exactly as a fetch would: the same
columns and dtypes, ``mid`` and ``spread`` computed as the decoder computes them, and the ticks
in the file's order.

That store mixes two sources under the same file names: days its Dukascopy fetcher downloaded
(the volume columns filled) and days its HistData.com importer converted (the volume columns all
null). Only the first are imported. HistData-lineage days run one hour late during European
summer time: on 2020 the ECB check matched them at the 14:15 Frankfurt fixing on CET days and one
hour later on every CEST day, and the summer hours sampled were Dukascopy's hour before. A day
file is classified by its volume columns, and one that is not a Dukascopy download is refused.

A day file is taken as the complete record of its UTC day, so an hour of it without a tick is
written as an empty hour. On a day without a file, an hour inside the weekend close is written as
a closed hour, as the fetcher writes it, and any other hour is left for the fetch stage to ask
Dukascopy for. A day file that is refused (not a Dukascopy download, a tick outside the day, time
running backwards, a non-positive or non-finite quote) leaves all its hours for the fetch stage.
An existing hour, fetched or imported, is kept unless ``force``. Every day file read is recorded
with its sha256 and its source in ``bronze/_manifest/fx_import/<PAIR>.json``.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.calendar import iter_days
from pipeline.constants import DAY_MS
from pipeline.fetch_fx import _TICK_SCHEMA, fx_market_closed
from pipeline.io import atomic_write_json, atomic_write_parquet, file_sha256
from pipeline.paths import fx_hour_path
from pipeline.symbols import canonical_fx_symbol

HOUR_MS = 3_600_000


def store_day_path(store: Path, pair: str, day: date) -> Path:
    return Path(store) / pair / "ticks" / f"{pair.lower()}_ticks_{day.isoformat()}.parquet"


def import_manifest_path(root: Path, pair: str) -> Path:
    return Path(root) / "bronze" / "_manifest" / "fx_import" / f"{pair}.json"


def _day_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def day_source(df: pl.DataFrame) -> str:
    """``dukascopy`` when both volume columns are filled, ``histdata`` when both are all null
    (the earlier system's HistData.com import), ``unknown`` otherwise (no rows, a missing column,
    or a mix)."""
    if df.is_empty() or not {"bid_volume", "ask_volume"} <= set(df.columns):
        return "unknown"
    nulls = (df["bid_volume"].null_count(), df["ask_volume"].null_count())
    if nulls == (0, 0):
        return "dukascopy"
    if nulls == (df.height, df.height):
        return "histdata"
    return "unknown"


def read_store_day(path: Path, day: date) -> pl.DataFrame:
    """One day file as bronze ticks (``ts_ms``, ``bid``, ``ask``, ``mid``, ``spread``).

    Raises ``ValueError`` when the file is not a Dukascopy download or not a clean record of
    its UTC day. A crossed quote (ask below bid) is kept as shipped, as the decoder keeps it.
    """
    df = pl.read_parquet(path)
    missing = [c for c in ("timestamp", "bid", "ask") if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    source = day_source(df)
    if source == "histdata":
        raise ValueError("volumes are null: a HistData.com day, whose timestamps run an hour late "
                         "during European summer time; not a Dukascopy download")
    if source != "dukascopy":
        raise ValueError("not recognisably a Dukascopy download (no rows, or volume columns missing or mixed)")
    ts = df["timestamp"].cast(pl.Int64).to_numpy()
    bid = df["bid"].cast(pl.Float64).to_numpy()
    ask = df["ask"].cast(pl.Float64).to_numpy()
    lo = _day_ms(day)
    if len(ts) and (ts.min() < lo or ts.max() >= lo + DAY_MS):
        raise ValueError(f"a tick is outside {day} UTC")
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        raise ValueError("timestamps go backwards")
    if not (np.isfinite(bid).all() and np.isfinite(ask).all()) or (bid <= 0).any() or (ask <= 0).any():
        raise ValueError("a non-positive or non-finite quote")
    return pl.DataFrame({"ts_ms": ts, "bid": bid, "ask": ask, "mid": (ask + bid) / 2.0, "spread": ask - bid},
                        schema=_TICK_SCHEMA)


def import_fx_ticks(root: Path, store: Path, pair: str, start: date, end: date, *, force: bool = False) -> dict:
    """Import ``[start, end]`` of one pair; see the module docstring. Returns the counts."""
    pair = canonical_fx_symbol(pair)
    root, store = Path(root), Path(store)
    man_path = import_manifest_path(root, pair)
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"pair": pair, "days": {}}
    manifest["store"] = str(store)
    counts = dict.fromkeys(("days", "rejected_days", "hours_ticks", "hours_empty", "hours_closed",
                            "hours_kept", "hours_left"), 0)
    for day in iter_days(start, end):
        path = store_day_path(store, pair, day)
        frame, entry = None, {"file": None}
        if path.exists():
            entry = {"file": f"{pair}/ticks/{path.name}", "sha256": file_sha256(path),
                     "source": day_source(pl.read_parquet(path))}
            try:
                frame = read_store_day(path, day)
                entry["rows"] = frame.height
                counts["days"] += 1
            except ValueError as exc:
                entry["rejected"] = str(exc)
                counts["rejected_days"] += 1
        by_hour: dict[int, pl.DataFrame] = {}
        if frame is not None and frame.height:
            keyed = frame.with_columns(((pl.col("ts_ms") - _day_ms(day)) // HOUR_MS).alias("_hour"))
            by_hour = {int(k[0]): g.drop("_hour") for k, g in keyed.partition_by("_hour", as_dict=True, maintain_order=True).items()}
        tally = dict.fromkeys(("ticks", "empty", "closed", "kept", "left"), 0)
        for h in range(24):
            hour = datetime(day.year, day.month, day.day, h, tzinfo=timezone.utc)
            out = fx_hour_path(root, pair, day, h)
            if out.exists() and not force:
                tally["kept"] += 1
                continue
            params = {"pair": pair, "hour": hour.isoformat()}
            if frame is not None:
                part = by_hour.get(h, pl.DataFrame(schema=_TICK_SCHEMA))
                params.update(imported=entry["file"], sha256=entry["sha256"])
                if part.is_empty():
                    params["empty"] = True
                tally["ticks" if part.height else "empty"] += 1
                atomic_write_parquet(part, out, schema_name="fx_ticks_v1", params=params)
            elif fx_market_closed(hour):
                params.update(empty=True, closed=True)
                atomic_write_parquet(pl.DataFrame(schema=_TICK_SCHEMA), out, schema_name="fx_ticks_v1", params=params)
                tally["closed"] += 1
            else:
                tally["left"] += 1
        entry["hours"] = {k: v for k, v in tally.items() if v}
        for k, v in tally.items():
            counts[f"hours_{k}"] += v
        manifest["days"][day.isoformat()] = entry
    manifest["imported_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    atomic_write_json(man_path, manifest)
    return counts
