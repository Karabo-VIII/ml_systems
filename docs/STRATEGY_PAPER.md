# Paper trading and replay

One engine walks a book of strategies forward one bar at a time. It runs two ways: over a past period (a replay) and on live Binance bars (paper trading). Both call the same code, so a strategy that was replayed is the strategy that is paper traded. The engine never sends an order.

Code: `strategy/paper.py` (the engine) and `strategy/feed.py` (the bars). Tests: `tests/test_paper.py`.

## How a trade happens

| Moment | What the engine does |
| --- | --- |
| Bar *t* closes | The rule reads the last `history_bars` closed bars, up to and including *t*, and says in or out. That is the target for the next bar. |
| Bar *t+1* opens | A changed target is filled at this open. Each side costs the fee plus the assumed slippage in `config/pipeline.yaml` (0.12% for crypto). |
| Bar *t+1* closes | The bar's result is booked, and the rule decides again. |

A rule is handed closed bars and nothing else, so it cannot read a bar that has not happened. The accounting is the census accounting (`strategy.census.account`): a bar earns `prev × gap + held × intra − cost`.

Each strategy on each instrument is one *sleeve*. It holds one unit or nothing and starts in cash. A round trip is one buy and the sell that closes it.

## A book

A book is a yaml file: the instruments, the side, and the strategies. Each strategy is a *spec* (`strategy/spec.py`), the one form every strategy is written in, whether or not it is a candidate. The smallest spec is a rule from `strategy/rules.py`, its settings and a timeframe. A spec can add:

- **`confirm`**: the rule must have been on for that many bars in a row.
- **`gates`**: other rules that must also be on. A gate can read the same bars, a higher timeframe, or another coin (for example BTC above its 50-day average). It uses the last gate bar that closed at or before the decision.
- **`hold`**: a minimum number of bars in a trade, and a wait after an exit.
- **`exits`**: `time_stop`, `trail_pct`, `trail_atr`, `stop_loss`, `take_profit`. An exit ends a trade early; the strategy then stays out until its condition has gone off and come back on. Exits are judged on closes and filled at the next open.

The census-style evaluator (`strategy/surface.py`), the replay and the live loop all read a spec through the same function, `spec.evaluate`.

```yaml
id: my_book
market: crypto
side: long_flat          # spot: long or cash
history_bars: 3000       # each decision reads at most this many closed bars
instruments: [BTCUSDT, ETHUSDT]
strategies:
  - {rule: roc, params: {n: 120}, cadence: time_4h}
  - {rule: sma_cross, params: {fast: 10, slow: 50}, cadence: time_15m}
  - rule: sma_cross
    params: {fast: 10, slow: 50}
    cadence: time_15m
    gates:
      - {rule: price_sma, params: {n: 50}, cadence: time_1h}                        # the 1h trend
      - {rule: price_sma, params: {n: 50}, cadence: time_1d, instrument: BTCUSDT}   # the market
    exits:
      - {kind: trail_atr, n: 14, k: 3.0}
```

`all_declared` in place of `strategies` takes every setting of a census declaration at the listed timeframes; `config/paper_walkthrough_2020.yaml` does that. Timeframes: 1m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 1d.

## Commands

```bash
# Replay a book over any past period, bars read from Binance public klines (no key).
python -m strategy.paper replay --book config/paper_book_live_demo.yaml --source binance --start 2020-09-01 --end 2020-09-15

# Replay from the pipeline's own bars.
python -m strategy.paper replay --book <book> --source gold --root data/u10 --start 2020-09-01 --end 2020-09-15

# One strategy on one coin, decision by decision.
python -m strategy.paper narrate --run runs/paper/<id>/<replay> --strategy "sma_cross(10,50)" --cadence time_15m --instrument BTCUSDT

# Paper trade on live bars: one tick, or keep ticking after every bar close.
python -m strategy.paper live --book config/paper_book_live_demo.yaml
python -m strategy.paper live --book config/paper_book_live_demo.yaml --loop
python -m strategy.paper status --book config/paper_book_live_demo.yaml

# No book file: any strategy, written inline as a spec, on any coins.
python -m strategy.paper replay --spec "{rule: roc, params: {n: 120}, cadence: time_4h}" --instruments BTCUSDT ETHUSDT \
    --source binance --start 2020-09-01 --end 2020-09-15
python -m strategy.paper live --spec "{rule: roc, params: {n: 120}, cadence: time_4h}" --instruments BTCUSDT --loop

# Compare the pipeline's bars with Binance's, bar for bar.
python -m strategy.feed check --root data/u10 --assets BTCUSDT --cadences time_5m time_15m --start 2020-09-01 --end 2020-09-15
```

A strategy given with `--spec` needs no file and no approval step: it is run as a book named `adhoc_` plus a hash of its content, so the same spec always resumes the same paper book. `--spec` takes several specs.

A replay writes `sleeves.parquet`, `trades.parquet`, `decisions.parquet`, `bars.parquet` and `meta.json` under `runs/paper/<book id>/replay_<start>_<end>_<source>/`. Live paper trading keeps `state.json`, `ledger.jsonl` and a bar cache under `runs/paper/<book id>/live/`. None of it is tracked.

A replay of a period outside 2020 reads that period. If it is a period no strategy has been chosen on, running a replay there spends it as unseen data.

## The two sources of bars

| Source | What it is |
| --- | --- |
| `gold` | The pipeline's built bars under a data root. |
| `binance` | Binance spot public klines over REST. Any period, any timeframe, no account. Also the live feed. |

Two conventions make them the same rows:

- **No bar without a trade.** Binance prints a flat kline for a period in which nothing traded. The pipeline has no bar there, so the feed drops those klines.
- **15 minutes.** The pipeline builds 15-minute bars since 2026-11-26. A data root built before that gets them as the exact aggregate of its 5-minute bars (first open, highest high, lowest low, last close, summed volumes). On all ten coins for all of 2020 the pipeline's 15-minute bars, that aggregate, and Binance's own 15-minute klines are the same bars.

## Live paper trading

- **The first tick takes its bearings.** Every sleeve starts in cash at the bar now forming. The first decision is taken when that bar closes, and the first fill is at the open after it.
- **A fill is the open of the new bar**, as Binance reports it, plus the cost. A real market order sent a moment after the close would fill near that price; the 0.02% slippage is an assumption, not a measurement.
- **Missed bars are replayed.** If the loop was not running, the next tick walks the missed bars in order. Those fills are flagged `late` in the ledger, because a stopped loop would not have traded them.
- **A book is tied to its file.** The live state records the hash of the book file and refuses to continue under a changed one.
- **Sleeves are accounted one by one.** Two sleeves on the same coin that trade against each other at the same open each pay their cost. A real account would net them and pay less.

## What real orders would need

The engine stops at the paper ledger. Sending orders needs the following, none of which exists yet:

1. A Binance key with spot trading and no withdrawal right, kept outside the repository.
2. An order adapter: market orders at the bar open, the venue's lot-size and minimum-notional rules, partial fills, and fees paid in the traded coin.
3. One net position per coin across the sleeves, and a comparison of the ledger with the account on every tick.
4. Guards: a capital limit per book, a stop that sells everything, no order on stale bars, and no duplicate order after a restart.
5. A process that stays up, since the loop has to see every bar close.
6. A run on Binance's spot test network before any money.

## What has been checked

In `tests/test_paper.py`:

- **Accounting.** A sleeve's wealth and costs equal the census accounting on the same positions, long-or-cash and long-short. Its round trips compound to its wealth, and every fill is at a bar's open.
- **No look-ahead.** Removing later bars changes no earlier decision or trade. A planted rule that reads the next bar is caught by the replay.
- **Live equals replay.** Ticks on a made-up feed, some of them missed, end in the same positions, round trips and wealth as a replay of the same bars. This includes a spec with a gate on another timeframe and a trailing stop.
- **Specs.** In `tests/test_spec.py`: a spec survives a round trip through yaml; a bare spec gives exactly the census rule; a gate never reads a bar that has not closed; hold rules and exits equal plain bar-by-bar loops; and a layered spec gives the same reading from a short history as from the full one.
- **Aggregation.** A 15-minute bar built from 5-minute bars is the exact coarser bar, with missing bars and a missing bucket.

On real data, the walkthrough book `config/paper_walkthrough_2020.yaml` (every census rule on 5m, 15m, 30m, 1h, 2h and 4h; the slice drawn from the hash of the committed file: 30 August to 13 September 2020):

- **Sources agree.** The pipeline's bars equal Binance's klines bar for bar on all 54 series (nine coins, six timeframes). A three-day replay run once from each source gave identical trades.
- **Bar by bar equals one pass.** 4,320 sleeves took 4.78 million decisions. Outside the coin-flip control, 18 differ from the same rule computed in one pass over the whole year. All 18 are exact ties between two averages (for example two moving averages both at 11618.161), where the last digit of floating-point rounding picks the side.
- **The coin-flip control differs by construction.** It is indexed by bar position, so on a 3000-bar history it draws another random path.

How often the rules trade on each timeframe, from the same walkthrough (a round trip costs 0.24%):

| Timeframe | Round trips per strategy and coin, per day | Cost per day at that pace |
| --- | --- | --- |
| 5m | 8.7 | 2.08% |
| 15m | 2.9 | 0.70% |
| 30m | 1.4 | 0.34% |
| 1h | 0.69 | 0.16% |
| 2h | 0.34 | 0.08% |
| 4h | 0.16 | 0.04% |

The walkthrough is a demonstration of mechanics on two falling weeks. It is not a test of any rule.

## Known limits

- **Exact ties.** A rule that compares two values with `>` can land on either side when they are equal to the last digit. The replay found 4 such decisions per million. A live run and a backtest can therefore differ on such a bar.
- **Crypto only.** FX has no live feed here, and the FX accounting (weekend bars, carry) lives in the census.
- **One unit per sleeve.** No sizing, no stop outside the rule, no netting across sleeves.
