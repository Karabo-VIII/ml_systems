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

## The second pass: other years, permutations, the selector

The first pass used one year. The second pass keeps its discipline (declare, run, freeze, read the sealed part once) and adds four things. Results are in `docs/STRATEGY_STATIC_V2.md`.

**Data tiers.** Each year has one job, fixed before it is read.

| Year | Job |
|---|---|
| 2020 | Seen. The first pass read all of it. |
| 2021 | First read: the 2020 ranking, unchanged (the carry-forward test). After that read it is exploration data. |
| 2022 | Sealed. Read once, for lists frozen on 2020 and 2021, scored from 15 January. |
| 2023 and later | Not fetched, not read. |

Bars for 2021 and 2022 are Binance's klines through `strategy/feed.py`, because the pipeline has built 2020 only. Before that path was trusted, the new evaluator on 2020 klines had to reproduce the census exactly, and it does.

**Carry-forward.** The cleanest test of a frozen ranking is a year it has never seen, with nothing re-chosen. The frozen list is compared with every other strategy on the same year (the base rate) and with the controls.

**Settings: plateaus, not peaks.** Every length of every declared setting is scaled by 0.5, 0.75, 1, 1.5, 2, 3 and 4. A *surface* is one declared setting on one timeframe with its seven versions. It has a *plateau* when at least five of the seven are robust (profitable in each year, positive per round trip in each year, at least 100 round trips) and the textbook setting is one of them. What goes to the sealed year is the textbook setting of a plateau surface that also passes the skill mark. The best cell is never carried: choosing it is where overfitting enters.

**Layers: paired effects, with a fair base and a placebo.** A fixed improvement (a gate, a hold rule, an exit) is applied to every rule at every timeframe and compared, rule by rule, with a base. One variant is judged by its effect over all rules, not on a rule picked for it.

- **A gate needs a fair base.** A gated rule sits in cash while its gate warms up (49 days for a 50-day average), and the bare rule trades those days. So a gated rule is compared with the same rule behind the same gate held open: always on, but invalid on exactly the same bars.
- **A gate needs a placebo.** A gate that only cuts time in the market looks helpful in any falling stretch. The placebo is the same gate with its on/off path moved round by half inside each year, over the gate's valid bars: the same time in the market and the same run lengths, at the wrong times. The verdict is the gated rule against its placebo, which is the gate's timing value.
- **A gate is also put on plain buy and hold.** A gate that times buy and hold as well as it times the rules is market timing, not a better rule.
- **A hold rule or an exit has no placebo**, and its gain mixes better timing, fewer fees and longer trades. Its paired change is split into the change before costs and the costs saved, and it counts as helping only if the change before costs is positive too.

The first version of this design compared a gated rule with the bare rule and moved the placebo's whole path, warm-up included. The other session showed from the construction that this charged gates for the early-2020 rally and flattered them in 2021. It was replaced, under a new declaration, before any layer verdict was used.

**The skill mark over two years.** The shift test stays inside each year: a strategy's position path slides within the scored period only, never across a period boundary. The two yearly p-values are combined by Fisher's method and the mark is a combined p of at most 0.01, so 1% of cells pass by luck.

**What a book's wealth is.** Book wealth compounds the equal-weight mean of the coins' bar returns. That amounts to rebalancing to equal weight every bar, and the rebalancing is not charged. On three 2021 books the other session measured it: charged at the declared cost it would take 1% to 5% off final wealth at 1h to 6h, and more at faster timeframes. Splitting the capital once and letting it drift gives very different numbers in a year like 2021 (one 1h book: 8.3 rebalanced, 55.6 drifting, because one coin made 500 times), so the convention must be stated with every book number.

**Skill is not the same as paying the fee.** A rule can time the market and still lose to costs. For each cell the report gives the cost per side its timing could afford: its result before costs, less what plain holding made on the same bars for the same time in the market, per unit traded. A timeframe is workable at a given fee only where that figure clears the fee.

**The rolling selector.** At each day t the strategies are ranked on their last 14 days, the picks are traded for the next 7 days, and the clock moves one day. Both windows are traded the way a trader would: flat at the start, sold at the end, costs on both, indicators running on the continuous history. A selection is compared with four things, and each comparison answers a different question:

| It has to beat | To show that |
|---|---|
| All strategies, equal weight | choosing is worth more than holding everything |
| Random picks with the same timeframes and rule families | the last fortnight adds something beyond choosing a timeframe and a family |
| The first day's picks, held fixed | re-choosing every day adds something over choosing once |
| The same number of picks ranked on six months | the LAST FORTNIGHT matters, and not just being a generally good strategy |

Inference uses non-overlapping weeks, a sign test and a moving-block bootstrap with four-week blocks, because market conditions last for weeks.

**One spec, three paths.** Every strategy in the second pass is a spec (`strategy/spec.py`). The same function reads it in the evaluator, in the bar-by-bar replay and in the live paper loop. The other session re-implemented the spec's parts blind and compared the three paths on the same bars: identical decisions, fills and wealth.

```bash
# carry-forward, settings, layers, selector: commit each declaration, then run it
python -m strategy.surface --declaration config/static_carry_v1.yaml
python -m strategy.surface --declaration config/static_permutations_v1.yaml --blocks grid
python -m strategy.rolling --declaration config/static_rolling_v1.yaml

python -m strategy.surface --declaration config/static_layers_v2.yaml

# freeze the lists for the sealed year from discovery numbers only; commit the file and the sealed declarations
python -m strategy.explore freeze

# read the sealed year once, in one sitting
python -m strategy.surface --declaration config/static_sealed_2022_carry.yaml --unseal y2022 --freeze config/static_sealed_2022_freeze.yaml
python -m strategy.surface --declaration config/static_sealed_2022_perm.yaml --unseal y2022 --freeze config/static_sealed_2022_freeze.yaml
python -m strategy.surface --declaration config/static_sealed_2022_layers.yaml --unseal y2022 --freeze config/static_sealed_2022_freeze.yaml
python -m strategy.rolling --declaration config/static_rolling_2022.yaml

# write the results document
python -m strategy.explore report
```

## Round three: expectancy, new ideas on three seen years, and a year held back

Results: `docs/STRATEGY_STATIC_V3.md`. After the second pass all three years (2020, 2021, 2022) had been read for every rule in the library. Round three therefore works differently: everything it finds on those years is a hypothesis, and the test is a year nobody has read.

**The year held back.** 2023 (scored from 15 January to 31 December) is named as sealed in every round-three declaration, so the runner never loads it. It has not been fetched. The lists for it are frozen and the runs are declared, and the read waits for the owner, because it spends the last unread year before the old project's wall (2024-05-15) and cannot be undone.

**Expectancy ledger.** `strategy/ledger.py` re-walks any list of specs and records each round trip: net result after both costs, and the state of the market when the trade was decided. A state is read from daily bars as of the close that decided the entry (the bar before the fill), never later. Volatility terciles for a year use the previous calendar year's breakpoints. The states are fixed in the declaration before the run. The ledger describes; pooled round trips are too dependent to test anything.

**The three-year freeze rule.** With three seen years, the two-year rule of the second pass is too easy. The pipeline session reviewed the first draft and found two holes, both closed before any run:

1. "Above buy and hold in 2022" is nearly free for anything partly in cash. The 2022 leg is now exposure-matched: the result before costs must be above what holding the same coins made on the same bars *for the same time in the market*.
2. Two rising years can carry a combined p-value alone (0.001, 0.001 and 0.5 combine to about 0.00006). The 2022 p-value must also be at most 0.20 on its own.

So: *robust* = book wealth above 1.0 in at least two of the three years and the exposure-matched 2022 leg; *skill* = Fisher's combined p of the three yearly shift tests at most 0.01 and the 2022 p at most 0.20. The no-skill controls are put through the same rule, and nothing is frozen from a declaration if one of its controls passes.

**New parts of the spec.**

- `rule: vote` is a consensus of member rules with an enter and an exit level. Its control is a consensus of twenty coin flips under the same levels, which shows what the band's long holds earn with no information.
- A `breadth` gate reads the share of a universe above its own average.
- In a `layers` block a variant gate marked `keep: true` stays real in the placebo and in the warm base. A composite of two gates then answers one question: what the second gate adds to the first.
- A `clock` block reads a slow timeframe's rule at the same clock-time lookback on faster bars (every length multiplied by the ratio of the bar widths), bare and with a twin that must hold one slow bar and wait one slow bar. Rules whose thresholds are in units of one bar's range, and oscillators with fixed levels, are reported apart: on a faster clock they are different rules.

**A gate built after looking.** The ledger showed that BTC was below its 200-day average on every scored day of 2022. The 200-day switches were declared after that and say so. Their run gives no verdict: a switch that is off all year has a placebo that is off all year, and a handful of flips is a handful of decisions. They are frozen for 2023 as a hypothesis.

**Other coins.** Every list was chosen on ten coins. `config/static_wider_v1.yaml` runs the frozen lists, spec for spec, on the 30 largest 2019 USDT pairs outside the ten. The list is point-in-time (knowable on 1 January 2020) and built from the venue's archive, which keeps delisted pairs. A series that ends is cash from its last bar and no successor is spliced in. The base rate is every textbook rule on the same 30 coins.

**Review.** As in the second pass, the pipeline session reviewed each declaration before it was committed and recomputed cells blind afterwards (the ledger, the consensus, the ranking rule behind gates).

```bash
# the expectancy ledger
python -m strategy.ledger --declaration config/static_expectancy_v1.yaml

# discovery on 2020-2022 (2023 is sealed in each declaration and is not loaded)
python -m strategy.surface --declaration config/static_vote_v1.yaml
python -m strategy.surface --declaration config/static_clock_v1.yaml --workers 2
python -m strategy.surface --declaration config/static_state_v1.yaml
python -m strategy.surface --declaration config/static_state_xs_v1.yaml
python -m strategy.surface --declaration config/static_state_slow_v1.yaml
python -m strategy.surface --declaration config/static_wider_v1.yaml

# freeze the lists for 2023 and write its declarations and the frozen book; reads no 2023 data
python -m strategy.round3 freeze

# write the results document
python -m strategy.round3 report
```

## Entries and exits

Until round three a rule was judged whole: in while its condition is on. The entry and exit study separates the two. A spec with `entry: edge` enters on the bar the rule's condition turns on and is ended only by declared exits. Every textbook rule, and fourteen no-skill control entries, is run with its own exit (the baseline) and with the same seven fixed exits: two that are a time stop only (12 and 48 bars), three trailing stops (3 and 5 ATR, and 5%), and two target-and-stop brackets (3 against 1.5 ATR, and 1.5 against 3 ATR). Levels are in units of ATR(22) on the strategy's own bars, so they scale with the coin and the timeframe, and no number is set per coin.

How it is read, all fixed in `config/static_exits_v1.yaml` before the run:

- **Timeframe first.** Every table and verdict is per timeframe, then per rule family. The ten coins appear as a spread, not as a choice.
- **Entry timing.** The two time-stop items have no price exit. The shift test on them slides the same entries to other dates of the same year, so it asks whether the entry has value with no exit involved.
- **An entry carries** when at least four of its seven items pass the three-year rule: the median of the menu, never the best item.
- **An exit helps a family** when, paired against each entry's own exit, it improves the median entry in each of the three years, for at least 60% of entries, before costs as well as after.
- **Controls** go through every verdict. Picking the best exit per entry is a selection step: the controls get the same pick, and the pair stays a hypothesis until an unread period or forward paper trading.

The trip table (`strategy/trips.py`) keeps one row per round trip and one per spec, coin and day for the same specs. From it come the horizon view (clock time held), the excursions in ATR units, the overshoot of fills past a stop or target level, whether a target was touched inside a bar, and the share of days, three-day windows and weeks that reached a return goal. Those are descriptions; none is a pass mark.

```bash
python -m strategy.surface --declaration config/static_exits_v1.yaml
python -m strategy.trips --declaration config/static_exits_v1.yaml
python -m strategy.round4 report      # docs/STRATEGY_STATIC_V4.md
```

Results: `docs/STRATEGY_STATIC_V4.md`.

## Files

| File | Role |
|---|---|
| `strategy/indicators.py` | Indicator building blocks, each from past bars only |
| `strategy/rules.py` | The rules: one function each |
| `strategy/nulls.py` | The shift test |
| `strategy/census.py` | The runner, the windows, the look-ahead gate |
| `strategy/rank.py` | Pass marks, freeze, sealed verdict, report |
| `config/strategy_static_2020.yaml` | The 2020 declaration |
| `strategy/spec.py` | The one form a strategy is written in, and its reader |
| `strategy/surface.py` | Evaluator of specs over declared periods of a multi-year history |
| `strategy/rolling.py` | The rolling selector |
| `strategy/explore.py` | Freeze for the sealed year and the second results document |
| `strategy/feed.py`, `strategy/paper.py` | Bars from the venue, the replay and the live paper loop |
| `config/static_carry_v1.yaml`, `config/static_permutations_v1.yaml`, `config/static_layers_v2.yaml`, `config/static_rolling_v1.yaml` | The second-pass declarations |
| `config/static_sealed_2022_*.yaml`, `config/static_rolling_2022.yaml` | The sealed year: the freeze and the four parts of its one read |
| `strategy/ledger.py`, `config/static_expectancy_v1.yaml` | The expectancy ledger and its declaration |
| `config/static_vote_v1.yaml`, `config/static_clock_v1.yaml`, `config/static_state_v1.yaml`, `config/static_state_xs_v1.yaml`, `config/static_state_slow_v1.yaml`, `config/static_wider_v1.yaml` | The round-three declarations |
| `strategy/round3.py` | Round-three analysis, the freeze for 2023 and the third results document |
| `config/static_sealed_2023_*.yaml` | The year held back: the freeze and the declared, unrun parts of its one read |
| `strategy/orders.py` | The order plan between a paper book and an account |
| `strategy/trips.py`, `config/static_exits_v1.yaml` | The trip table, and the declaration of the entry and exit study |
| `strategy/round4.py`, `config/static_sealed_2023_exits.yaml` | Round-four analysis and results document, and the cells it adds to the 2023 freeze |
