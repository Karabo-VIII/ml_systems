# Validating static rules: the method

How this project decides whether a fixed trading rule is worth anything. It applies to layer 1 of `docs/STRATEGY_CATALOG.md` (one indicator, one fixed setting, no filter) on any market the pipeline builds. The first use is calendar 2020, declared in `config/strategy_static_2020.yaml`; results are in `docs/STRATEGY_STATIC_2020.md`.

## The idea in one paragraph

A static rule is a fixed formula. Nothing in it is fitted, so the rule itself cannot overfit. What can overfit is the choice: try 700 rules and some will look good by luck. The method therefore does three things. It makes sure no rule can see the future. It asks of each rule whether its timing beat the same trades placed at other times, which separates skill from simply being in a rising market. And it chooses on one part of the year and checks, once, on a part that was kept shut.

## The chain of checks

Each step must hold before the next is trusted.

| # | Check | What it rules out | Where |
|---|---|---|---|
| 1 | **Declared first.** Rules, settings, windows and pass marks are in one file, committed before any result. The runner refuses an uncommitted file and records its hash. | Choosing the test after seeing the answer | `config/strategy_static_2020.yaml`, `strategy/census.py` |
| 2 | **No look-ahead.** For every setting, the decision at bar t from the full history must equal the decision from history cut at t. Run on made-up data in the tests and on real bars before every census. A rule planted to read the next close must fail. | A rule that peeks | `census.truncation_failures`, `tests/test_rules.py` |
| 3 | **Right direction.** On a one-way rise no trend rule may be short; turned upside down, every decision of a symmetric rule must flip sign. | A rule coded backwards, which a shape check would not notice | `tests/test_rules.py` |
| 4 | **One accounting.** A decision at the close of bar t is filled at the open of bar t+1. Costs are charged on every change of position. The fast accounting in the census equals the engine to 15 decimal places. | Same-bar fills, missing costs, two engines that disagree | `strategy/engine.py`, `tests/test_census.py` |
| 5 | **Controls.** A weekday rule and a random rule run through the whole chain and must not pass. A planted skilful rule must be flagged. | A test that cannot say no, or cannot say yes | declaration `controls`, `tests/test_census.py` |
| 6 | **Skill, not exposure.** The shift test below. | Profit that came from being long in a rising year |
| 7 | **Choose, then check once.** Pass marks on eight months, a frozen list, one read of four sealed months. | A winner picked by trying enough rules |
| 8 | **Count the trials.** Everything declared counts, pass or fail. The report shows how many passes luck alone would give. | Hiding the losers |

## The split

The year is cut by calendar month into three groups that each hold one month from every quarter.

| Group | Months | Use |
|---|---|---|
| FIND | Jan, Apr, Jul, Oct | Rank |
| CONFIRM | Feb, May, Aug, Nov | Must also be profitable here |
| SEALED | Mar, Jun, Sep, Dec | Read once, after the list is frozen |

FIND and CONFIRM together are "discovery". A plain three-way cut by date would put one market mood in each part (2020: a crash, a recovery, a run-up) and the check would test the mood. Rotating months gives every group a share of each.

Two guards go with it. The first 7 days of every month are not scored, because a position opened late in one month is still running early in the next, and that would tie neighbouring groups together. And the same list is also shown on a plain contiguous cut (Jan-Apr, May-Aug, Sep-Dec), at reveal time only.

A rule is run once over the whole year and its bar-by-bar returns are then assigned to months. Indicators warm up on whatever history came before. That is not a leak: a fixed formula learns nothing from the bars it reads.

## The skill test

For one strategy, take the path of positions it actually held. Slide that whole path along the year by some number of bars, wrapping at the end, and score it again on the same returns. The slid copy has exactly the same number of trades, the same holding periods, the same share of time in the market and pays the same costs. The only thing that changed is when.

Do this for every slide between 5% and 95% of the year. The **p-value** is the share of slid copies that did at least as well as the real one. A small p means the rule's timing mattered. A rule that is simply long most of the time in a rising market gets a p near one half, however much money it made.

Three details keep it honest:

- **Warm-up is left out.** Only the bars where the rule has a defined signal are slid. Otherwise a slow rule that was still warming up through a crash would be credited with avoiding it.
- **All instruments slide together.** The pooled test moves every instrument by the same number of bars, so coins that rise and fall together are not counted as ten separate pieces of evidence. The report gives the effective number of independent instruments.
- **It is exact and fast.** The summed return of a slid path is a correlation, so all slides come from two Fourier transforms (`strategy/nulls.py`).

## What a strategy is and how it is scored

A **strategy** is a rule, a setting and a timeframe, traded on every instrument at once in an equal-weight book. Settings are textbook values, the same bar counts at every timeframe.

An instrument is **eligible** for a strategy if the rule has a signal on at least half of the scored discovery bars. A strategy needs five eligible instruments. Coins listed late in the year, and slow rules on daily bars, fall out here; the report says so instead of scoring them on a few weeks.

Discovery pass marks, all needed:

| Mark | Requirement |
|---|---|
| P1 profit | Book wealth above 1.00 in FIND and in CONFIRM, each on its own |
| P2 skill | Pooled p-value at most 0.05 over discovery |
| P3 breadth | At least 60% of eligible instruments profitable |
| P4 months | Book positive in at least 5 of the 8 discovery months |
| P5 enough to judge | Eligible, with at least 30 trades |

Passers are ranked by discovery book wealth, ties to the smaller drawdown. That ranked list is written to a freeze file and committed. Only then are the sealed months scored:

| Mark | Requirement |
|---|---|
| V1 | Book wealth above 1.00 on the sealed months |
| V2 | Pooled p-value at most 0.10 on the sealed months |

**Validated** means frozen, V1 and V2. The freeze also fixes a five-strategy book (the top-ranked passers that are not near-copies of each other), scored on the sealed months in the same read.

Shown beside every row, never used to pass or rank: drawdown, time in market, trades, costs, buy and hold on the same bars, and the share of rally gains kept next to the share of decline losses taken. Rallies and declines are marked after the fact at a fixed swing size, so they describe a result and cannot select one.

## Conventions a replication must match

An indicator has more than one published form. These are the forms used here. A second, independent implementation written from this list reproduced the library bar for bar.

| Item | Convention |
|---|---|
| Rule output | A state in {+1, 0, -1} and a warm-up flag, from bars 0..t. Long-or-cash holds the state above zero; long-short holds the state. |
| Exponential average (EMA) | alpha = 2/(n+1), seeded by the plain mean of the first n values; the first n-1 bars are warm-up |
| Wilder smoothing (RSI, ATR, ADX) | alpha = 1/n, seeded the same way |
| True range | max(high - low, abs(high - prior close), abs(low - prior close)); the first bar is high - low |
| RSI | Wilder's, on close-to-close changes; 100 when there were no losses |
| ADX | True range and directional movement from the second bar; +DI and -DI over ATR(n); ADX is the Wilder average of DX |
| Bollinger bands, z-score | Population standard deviation (divide by n) |
| Stochastic | Raw %K over n bars, then a plain average over the smoothing length; 50 when the range is zero |
| CCI | Typical price against its average, divided by 0.015 times the mean absolute deviation from that same average |
| Supertrend | Bands at the median price plus or minus k times ATR(n), ratcheted; starts in an up-trend on the first bar with an ATR |
| Parabolic SAR | Wilder's; starts long if the second high is at or above the first, else short; the stop may not enter the prior two bars' range |
| Ichimoku | Spans read at bar t are the ones computed `kijun` bars earlier |
| Stateful rules (Donchian, ATR channel, Keltner, the fades) | A long machine and a short machine run separately and are netted; an exit beats an entry on the same bar |
| Donchian | Entry and exit levels use the prior bars only; the current bar is not in its own channel |
| Same bar counts at every timeframe | A 20-bar setting is 20 bars on 1m and on 1d |
| Fill and cost | Decision at the close of bar t, fill at the open of bar t+1; the gap from prior close to this open is earned at the old position, the bar itself at the new one; cost on every unit of position change, on the fill bar |
| Calendar | UTC. A bar belongs to the day and month it covered, so a bar that closes at midnight belongs to the day before |

## What differs for FX

The rules, settings, windows, shift test and pass marks are the same. Four things are handled differently, all fixed in `config/strategy_static_2020_fx.yaml` before any FX number was seen.

| Item | Handling | Why |
|---|---|---|
| Side | Long-short is the ranked side | A currency pair has no natural long side |
| Sunday bars | A bar that opens on a Saturday or Sunday (UTC) is removed at every timeframe | FX reopens on Sunday evening with a 2 to 3 hour stub bar and very wide spreads. Without it the week starts Monday 00:00 UTC and a 20-bar daily rule sees five bars a week. The Sunday-evening move is still counted, inside the weekend gap, at the position held over the weekend. |
| Carry | Interest accrues on a held position: position times the policy-rate difference (base minus quote) times elapsed days over 365 | A position held overnight earns or pays it. It is folded into the same returns the accounting and the shift test use. It is a proxy: a broker's swap rate adds a markup. |
| Costs and volume | The recorded spread of the fill bar plus the fee; volume rules run on tick counts; the two rules that need a buy/sell split are left out | FX has quotes, not traded volume |

After the change that added the weekend rule and carry, the crypto discovery census was run again and every output table was identical to the committed run, row for row.

## Reading the luck checks

| Check | Good sign |
|---|---|
| Passes at p 0.05 against the number expected by luck (5% of eligible) | Clearly more than luck gives |
| Kept by Benjamini-Hochberg at 10% | Any at all; one year gives little room |
| Rank correlation, FIND against CONFIRM, and discovery against sealed | Above zero: doing well in one set of months went with doing well in another |
| Probability of backtest overfitting | Well under one half |
| Sealed marks cleared by the frozen list against everything else | The frozen list clears them more often than the rest |
| Frozen strategies with sealed p at most 0.10, against one in ten of the list | Clearly more than one in ten. If it is about one in ten, the sealed result is noise, whatever the profit: in a rising year a long-or-cash book is profitable almost by default, so profit alone proves little. |

One year is thin evidence. Daily bars give a few hundred scored bars and a handful of trades per coin. The method reports that weakness; it does not hide it.

## What a pass does and does not mean

A validated strategy made money after costs in months it was not chosen on, on most instruments, and its timing beat the same trades placed elsewhere. It does not mean the strategy will work next year. 2020 was one market, mostly rising, and the earlier projects had already looked at it. The next proof is the same method on other years, where the declaration can be written without anyone having seen the outcome.

## Running it

```
pytest tests/test_rules.py tests/test_census.py tests/test_rank.py

# 1. commit the declaration, then score the discovery months
python -m strategy.census --declaration config/strategy_static_2020.yaml --market crypto --mode discovery

# 2. apply the pass marks, rank, write the freeze file; commit it
python -m strategy.rank freeze --declaration config/strategy_static_2020.yaml --market crypto

# 3. read the sealed months once
python -m strategy.census --declaration config/strategy_static_2020.yaml --market crypto --mode reveal \
    --freeze config/static_2020_v1_crypto_freeze.yaml

# 4. write the results document
python -m strategy.rank report --declaration config/strategy_static_2020.yaml config/strategy_static_2020_fx.yaml
```

Outputs land in `runs/strategy/<id>/<market>/<mode>/` (not tracked): one row per strategy, side, instrument and window in `cells.parquet`; the pooled book in `strategies.parquet`; monthly and daily book returns; and `meta.json` with the commit, the declaration hash and a hash of every input file. Given the same commit and the same inputs, the numbers are reproduced exactly.

## Using it again

For another year, another market or another layer, write a new declaration with a new id: copy the file, change the scope, the rules and the windows, commit it, run the four steps. Do not edit a declaration that already has results. Adding a rule means a function in `strategy/rules.py` that returns a signed state and a warm-up flag from past bars only; the tests in `tests/test_rules.py` pick it up from the declaration.

## Files

| File | Role |
|---|---|
| `strategy/indicators.py` | Indicator building blocks, each from past bars only |
| `strategy/rules.py` | The rules: one function each |
| `strategy/nulls.py` | The shift test |
| `strategy/census.py` | The runner, the windows, the look-ahead gate |
| `strategy/rank.py` | Pass marks, freeze, sealed verdict, report |
| `config/strategy_static_2020.yaml` | The 2020 declaration |
