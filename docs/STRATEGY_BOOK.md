# Strategy book: how we build, judge and choose strategies

**Status (2026-12-07, corrected 2026-12-08).** This book replaces "one yearly number per rule" as the way strategies are judged. It sets out the atomic view the owner asked for, records what the first test of that view found on the three largest coins in 2020, and states the working strategy and the tests it still has to pass. Earlier results (`docs/STRATEGY_STATIC_*.md`) stay valid as records; where they pooled years, coins or families, read them as bundles.

Binding constraints are unchanged:
- crypto spot, long or cash, no leverage;
- 12 basis points a side;
- 2023 is sealed (not fetched, not read) until the owner says otherwise;
- 2020 to 2022 have been seen, so anything found on them is a hypothesis.

## 1. The atomic view

A strategy is never judged by one number for a year. It is judged per atom:

| Level | Atom | Question it answers |
|---|---|---|
| Market | timeframe x phase | What is the market doing here, at this scale? |
| Strategy | rule x setting, with every length set in clock time | What is it built to catch? |
| Profile | strategy x phase | What is it good and bad at? |
| Decision | slot = lookback L (judge on the last L days) + hold H (re-decide after H days), rolling | Which one do I trade now, and for how long? |

**Each timeframe is its own market.** A 15m range can sit inside a 1h up leg; a 5m up leg is about +4% over 7 hours, a 4h one about +50% over two weeks (BTC to BNB, 2020).

**Phase** is marked with hindsight by the move finder (`review/moves.py`), on each timeframe's own closes:
- a turning point is confirmed when price reverses 4 x ATR(22);
- a leg of at least 8 ATR is an **up** or **down** leg;
- anything smaller is **sideways** (a swing inside a range, or a shallow pullback).

The map is for diagnosis only: it reads the future and nothing in `strategy/` may import it.

**A profile has three numbers per phase, always beside the coin flips:**
- **kept**: the share of the up legs' log move the strategy earned while in them;
- **took**: the share of the down legs' log move it sat through;
- **sideways P&L**: what it made or lost in sideways stretches, costs included.

Buy and hold is 1.00 / 1.00 and whatever the sideways stretches gave. A long-only trend strategy should keep a lot, take little, and lose little sideways.

**Settings are laid out in clock time, not bars.** A lookback is a span of time (6h, 12h, 1d, 2d, 4d, 8d, 16d, 32d, 64d). The same span is read on every bar size, so a "32-day" moving-average cross is the same idea on 5m and on 1d bars. Fast/slow ratios are varied too (textbook, 1/2, 1/8).

**Instrument-agnostic is a claim to check, never an assumption.** A setting must rank similarly on every coin before it is treated as coin-free.

**Every result has a floor and a ceiling:**
- floor: the coin flips (random entries with the same costs) and a random setting;
- ceiling: the hindsight best (the best setting in each slot, or perfect phase timing).

The real result is placed between them.

## 2. What the first test found (BTC, ETH, BNB, 2020)

Scope:
- 6,499 distinct settings: 54 trend rules (moving average, oscillator, breakout, volume) x 9 clock lookbacks x 3 fast/slow ratios x 10 bar sizes from 5m to 1d, each counted once per bar size;
- each also run with a sideways filter;
- 12 coin flips per bar size;
- scored on each bar size's own phase map, then in two-week walk-forward slots.

**Recompute.** The pipeline session recomputed sections 2.1, 2.2 and 2.5 blind from their written definitions. It caught two things:
- the first version of this book counted a setting reached from two textbook settings of one rule twice (7,580 instead of 6,499); every table here is the corrected one;
- ties at the cut in 2.5 (below).

With both fixed, every cell from 30m to 1d is identical in the two implementations. At 15m two cells differ by 1 to 3 points. The 5m rows are still being recomputed.

The year was a bull year (held: +302%, +470%, +172%), so results that depend on being in the market are flattered.

### 2.1 Clock time, not bar size, decides the result

Median year result by lookback, median of the three coins:

| Bar | 6h | 12h | 1d | 2d | 4d | 8d | 16d | 32d | 64d |
|---|---|---|---|---|---|---|---|---|---|
| 5m | -92% | -65% | +2% | +99% | +137% | +136% | +171% | +242% | +172% |
| 15m | -91% | -63% | +15% | +102% | +131% | +154% | +180% | +253% | +175% |
| 1h | -74% | -45% | +11% | +100% | +137% | +155% | +183% | +254% | +180% |
| 4h | | | +50% | +103% | +127% | +151% | +194% | +271% | +196% |
| 1d | | | | | +111% | +123% | +174% | +246% | +182% |

The rows are nearly the same. A trend rule with a lookback of a few weeks does about as well on 5m bars as on 1d bars. **"5m and 15m lose everywhere" (rounds one to four) was a statement about the textbook lookbacks, which are a few hours at 5m, not about the bar size.** Lookbacks under a day lose on every bar size. In 2020 the best lookback was about 32 days on every bar size; that is one bull year, and the falling year 2022 decides whether it holds.

### 2.2 The trend rules do catch trends; the losses are in sideways stretches

Median profile per bar size (all lookbacks):

| Bar | Kept | Took | Sideways P&L | Coin flips: kept / took / sideways |
|---|---|---|---|---|
| 5m | 0.55 | 0.50 | -65% | 0.40 / 0.59 / -84% |
| 1h | 0.57 | 0.45 | -56% | 0.42 / 0.52 / -44% |
| 4h | 0.61 | 0.34 | -47% | 0.46 / 0.69 / -29% |
| 8h | 0.60 | 0.26 | -23% | 0.52 / 0.37 / -20% |
| 1d | 0.54 | 0.28 | -12% | 0.52 / 0.75 / -6% |

On every bar size the trend rules keep more of the up legs than random entries, and sit through less of the down legs. They lose more than random entries in sideways stretches: that is the cost of a trend rule, and the place to improve. Longer lookbacks cut the sideways loss (on 1h bars: -74% at 6h, -29% at 64 days).

By family:
- breakout rules take the least of down legs (0.16 to 0.39) but also keep the least of up legs;
- moving-average rules keep the most (0.56 to 0.63).

### 2.3 Settings rank alike across coins on fast bars, less so on slow ones

Rank correlation of the settings' year results between coins:
- 0.79 to 0.89 on 5m to 1h bars;
- 0.39 to 0.77 on 4h to 1d bars, where a year holds few trades and luck weighs more.

On the three largest coins, one setting can serve every coin. The 30 other coins of round three showed weaker trend skill, so this is checked coin by coin before it is relied on.

### 2.4 The first sideways filter failed, and why

Filter: stand aside unless the efficiency ratio (net move over path length) over the setting's own lookback is at least 0.25. Results:
- on 5m to 1h bars it kept the strategies out of the market almost entirely: over a long lookback counted in small bars the path is long, so the ratio never reaches 0.25;
- on 1d bars it cut the sideways loss (-8% against -12%) and the down legs taken (0.16 against 0.28), but halved the up legs kept (0.26 against 0.56), and the year fell from +164% to +76%.

Lesson: a filter has to be scaled like everything else (in clock time or ATR, not a fixed number on bars), and it has to be judged on all three phase numbers, not on the sideways one alone.

### 2.5 Choosing in real time: two-week slots

Every 14 days from 6 January 2020:
- rank the settings of one bar size by their mean result on the three coins over the trailing L days;
- hold the top 1, or the top 5 as equal sleeves, for 14 days on each coin, charging the switch;
- **tie rule:** settings that tie at the cut are taken whole, with equal weight, so the pick does not depend on the order of a list.

There were 25 slots x 3 coins.

| Choice (4h bars) | Median two weeks | Share of slots up | Worst tenth | Year (median coin) |
|---|---|---|---|---|
| Buy and hold | +6.6% | 69% | -27.2% | +219% |
| Random setting | +2.1% | 63% | -8.5% | +115% |
| Coin flips | +2.8% | 69% | -19.8% | +32% |
| Trailing 30d, top 5 | +0.6% | 56% | -13.2% | +99% |
| Trailing 180d, top 5 | +4.0% | 61% | -8.3% | +259% |
| Hindsight best per slot (ceiling) | +11.6% | 89% | -0.5% | +2274% |

The same pattern holds on 15m, 1h, 8h and 1d bars:
- **long ranking windows beat short ones** (180 days over 90 over 30), as in round two;
- **the top 5 beat the top 1**: a single pick chases noise;
- with 180 days and the top 5 the year matched or beat holding (+215% to +281%), with a worst tenth of fortnights of -7.5% to -9.7% against holding's -27%;
- the median fortnight is below holding's in a bull year: the strategy gives up some rise to avoid most of the falls.

**Ties, and what they say about "selection".** At the cut, many settings often share one score because over the ranking window they held the same positions, which in a rising stretch mostly means long throughout. At 4h, the cut was tied in 6 of 25 slots at L = 30, 11 of 25 at L = 90 and 6 of 25 at L = 180. The largest tied group was 102 settings with only 2 distinct position paths. Over the year the 600 settings at 4h give 592 distinct daily paths, but at a given cut a "top 5" can be five copies of "be long". So in 2020 part of what looks like the selector choosing is the selector saying "stay in". This weakens "top 5 beats top 1" and "long windows beat short ones" as evidence of selection skill until a falling year is run. From now on a slot table carries the number of distinct position paths in each pick, and settings are grouped by position path before they are ranked.

The hindsight ceiling (+11% to +14% a fortnight) is far above anything a rule reached. Most of that gap is the phase-timing problem itself, and no method here closes it.

## 3. The working strategy (a hypothesis, not a result)

**Trend core.**
- Rules: trend rules (moving average, breakout, oscillator, volume).
- Lookback: in clock time, 16 to 64 days.
- Bar size: 1h to 4h, which balances reaction speed against fees and keeps the cross-coin agreement high.
- Selection: re-ranked every 14 days on the trailing 180 days, pooled over the coins, holding the top 5 as equal sleeves.
- Coins: the same setting on every coin.
- Falling markets: cash in down legs is the rule's own doing.

It has not yet passed:
1. 2021 and the falling year 2022 (seen years, but not used to build it);
2. the ten coins and the point-in-time lists of `config/universe_pit.yaml` (u10 carries survivorship);
3. a sideways reader scaled in clock time, judged on kept, took and sideways together;
4. thresholds and exits beyond the rules' own (the grid varied lengths and ratios only);
5. 2023, the sealed year, read once if and when the owner decides.

Until then it is paper only. Nothing sends an order to the venue without the owner's explicit go.

## 4. The procedure for any strategy, from now on

1. **Declare** the rule, its clock-time grid, the bar sizes, the coins and the controls before any result is read (as in `docs/STRATEGY_STATIC_METHOD.md`).
2. **Phase profile** per bar size and per coin: kept, took, sideways P&L, entry lag, round trips, beside the coin flips.
3. **Clock-time view:** results by lookback on every bar size. A setting is a region, never a point; a lone peak is noise.
4. **Coin check:** the ranks of settings agree across coins before a setting is treated as coin-free.
5. **Slots:** walk forward with a declared lookback L and hold H (14 days to start), against holding, a random setting, the coin flips and the hindsight ceiling. Declare the tie rule (tied settings at the cut are taken whole) and report the distinct position paths in each pick. Report the median slot, the share up, the worst tenth (the mean of the worst tenth of slots), and the year.
6. **Other years and other coins** before anything is called robust: 2021, 2022, the point-in-time lists.
7. **Blind recompute** by the other session before any result goes to the owner, as in rounds two to four.
8. **Sealed year** only with a committed freeze and the owner's go.

Never conclude from a number pooled over years, coins or families. When a table must pool, it says so and the per-atom table sits beside it.

## 5. Open questions, in order

1. Run section 2 on 2021 and 2022, and on the ten coins: does the 16 to 64 day plateau survive the bear year?
2. A sideways reader in clock time (efficiency ratio or ADX over a fixed time span, or the higher bar size's phase), judged on all three phase numbers.
3. Mean-reversion rules on the same atoms: are they the specialists for sideways stretches that trend rules lack?
4. Higher bar size for direction, lower for timing: does a 4h up leg improve 15m entries?
5. Fills: stops and targets resting on the exchange rather than read on closes (round four measured the overshoot at 0.5 to 0.7 ATR).
6. FX, once its data is certified.
