# Strategy book: how we build, judge and choose strategies

**Status (2026-12-07; corrected and extended 2026-12-08; unseen-coin results 2026-12-09).** This book replaces "one yearly number per rule" as the way strategies are judged. It sets out the atomic view the owner asked for, records what that view found on the three largest coins in 2020, 2021 and 2022 and how the results were checked against the live Binance feed, and states the working strategy and the tests it still has to pass. Earlier results (`docs/STRATEGY_STATIC_*.md`) stay valid as records; where they pooled years, coins or families, read them as bundles.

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

## 2. What the test found (BTC, ETH, BNB, 2020 to 2022)

Scope, the same in every year:
- 6,499 distinct settings: 54 trend rules (moving average, oscillator, breakout, volume) x 9 clock lookbacks x 3 fast/slow ratios x 10 bar sizes from 5m to 1d, each counted once per bar size;
- each also run with a sideways filter;
- 12 coin flips per bar size;
- scored on each bar size's own phase map, then in 25 two-week walk-forward slots from the first Monday of the year.

2020 was run first and section 3's first working strategy was written on it alone. 2021 and 2022 were run afterwards, with five hypotheses declared before any result was read (2.8).

Holding the coins: 2020 +302% / +470% / +172% (BTC / ETH / BNB), 2021 +60% / +399% / +1270%, 2022 -64% / -67% / -52%.

**Recompute.** The pipeline session recomputed sections 2.1, 2.2 and 2.5 blind for all three years from their written definitions (15m to 1d; 5m in 2020). Every cell is now identical in the two implementations. On the way it caught five things, all fixed in every table here:
- a setting reached from two textbook settings of one rule was counted twice (7,580 settings instead of 6,499);
- ties at the cut in 2.5 (below);
- 25 of the 2020 tasks (Aroon and CCI at 16 to 64 days on 5m and 15m bars) had been dropped: an indicator ran out of memory and the runner swallowed the error. The indicator is fixed and the runner now counts failures out loud;
- the phase map of 2020 and 2021 read up to two months past the year end, which 2022 cannot (2023 is sealed). The map now stops at the year end in every year: the last, open leg takes its size label up to its extreme, and the bars after the extreme stay unlabelled;
- where a coin has no up (or down) leg at a bar size, its share is undefined: the coin median is then taken over the coins that have one, marked (2c).

Conventions: a median of year results is taken on log results and then converted; the worst tenth is the mean of the lowest 7 of the 75 coin-slots.

### 2.1 Clock time, not bar size, decides the result

Median year result by lookback, median of the three coins (the other bar sizes lie between these rows):

| Year | Bar | 6h | 12h | 1d | 2d | 4d | 8d | 16d | 32d | 64d |
|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | 5m | -92% | -65% | +2% | +99% | +137% | +136% | +171% | +241% | +170% |
| 2020 | 1h | -74% | -45% | +11% | +100% | +137% | +155% | +183% | +254% | +180% |
| 2020 | 4h | | | +50% | +103% | +127% | +151% | +194% | +271% | +196% |
| 2020 | 1d | | | | | +111% | +123% | +174% | +246% | +182% |
| 2021 | 5m | -92% | -60% | +11% | +70% | +51% | +112% | +156% | +225% | +223% |
| 2021 | 1h | -76% | -19% | +41% | +80% | +95% | +138% | +187% | +249% | +258% |
| 2021 | 4h | | | +23% | +78% | +78% | +120% | +185% | +252% | +255% |
| 2021 | 1d | | | | | +54% | +132% | +176% | +231% | +246% |
| 2022 | 5m | -98% | -86% | -68% | -61% | -37% | -28% | -28% | -26% | -33% |
| 2022 | 1h | -92% | -78% | -61% | -57% | -34% | -26% | -25% | -25% | -32% |
| 2022 | 4h | | | -55% | -45% | -31% | -25% | -25% | -26% | -28% |
| 2022 | 1d | | | | | -23% | -22% | -22% | -27% | -28% |

Within a year the rows are nearly the same: a trend rule with a lookback of a few weeks does about as well on 5m bars as on 1d bars. **"5m and 15m lose everywhere" (rounds one to four) was a statement about the textbook lookbacks, which are a few hours at 5m, not about the bar size.** Lookbacks under a day lose on every bar size in every year.

The best lookback fell in 16 to 64 days on 10 of 10 bar sizes in 2020 and 2021 and on 8 of 10 in 2022 (at 15m and 30m, 8 days beat 32 days by under a point). In 2022 every cell loses; lookbacks of 8 to 64 days lose least (-19% to -34%, against -64% for holding the median coin). This plateau is the one finding that held in all three years.

### 2.2 The trend rules catch trends; the losses are in sideways stretches

Median profile per bar size (all lookbacks):

| Year | Bar | Kept | Took | Sideways P&L | Coin flips: kept / took / sideways |
|---|---|---|---|---|---|
| 2020 | 5m | 0.55 | 0.50 | -65% | 0.40 / 0.59 / -84% |
| 2020 | 1h | 0.57 | 0.45 | -53% | 0.42 / 0.52 / -43% |
| 2020 | 4h | 0.61 | 0.34 | -47% | 0.45 / 0.69 / -29% |
| 2020 | 8h | 0.60 | 0.26 | -23% | 0.51 / 0.37 / -20% |
| 2020 | 1d | 0.54 | 0.28 | -10% | 0.51 / 0.75 / -6% |
| 2021 | 5m | 0.52 | 0.44 | -53% | 0.42 / 0.56 / -72% |
| 2021 | 1h | 0.53 | 0.43 | -72% | 0.49 / 0.52 / -55% |
| 2021 | 4h | 0.58 | 0.43 | -44% | 0.50 / 0.63 / -16% |
| 2021 | 8h | 0.63 | 0.41 | -56% | 0.60 / 0.60 / -41% |
| 2021 | 1d | 0.65 | 0.51 (2c) | -47% | 0.44 / 0.28 (2c) / -34% |
| 2022 | 5m | 0.40 | 0.37 | -52% | 0.37 / 0.61 / -70% |
| 2022 | 1h | 0.39 | 0.33 | -31% | 0.44 / 0.56 / -4% |
| 2022 | 4h | 0.44 | 0.31 | -16% | 0.51 / 0.54 / +13% |
| 2022 | 8h | 0.43 | 0.30 | +0% | 0.46 / 0.57 / +31% |
| 2022 | 1d | 0.39 (2c) | 0.28 | +0% | 0.54 (2c) / 0.42 / +12% |

- **Down legs:** the trend rules sit through less of them than the coin flips on every bar size in 2020 and 2022, and on 5m to 8h in 2021. The exceptions (2021 at 12h and 1d) rest on 4 and 2 down legs over three coins.
- **Up legs:** they keep more than the coin flips in 2020 and 2021, but less in 2022 on 9 of 10 bar sizes. In a falling year the up legs are short rallies, which a trend rule enters late.
- **Sideways:** they lose more than random entries in most cells. That is the cost of a trend rule, and the place to improve. Longer lookbacks cut it (2020 on 1h bars: -74% at 6h, -27% at 64 days).

By family (2020): breakout rules take the least of down legs (0.16 to 0.39) but also keep the least of up legs; moving-average rules keep the most (0.56 to 0.63).

Up and down leg counts, summed over the three coins (up | down): 2020 4h 31 | 11, 8h 18 | 5, 1d 8 | 3; 2021 4h 24 | 18, 8h 16 | 8, 1d 11 | 2; 2022 4h 20 | 27, 8h 8 | 17, 1d 2 | 6. On slow bars a share rests on a handful of legs.

### 2.3 Settings rank alike across coins on fast bars, less so on slow ones

Rank correlation of the settings' year results between coins:

| Year | 5m to 1h | 4h to 1d |
|---|---|---|
| 2020 | 0.79 to 0.89 | 0.39 to 0.77 |
| 2021 | 0.76 to 0.89 | 0.44 to 0.72 |
| 2022 | 0.73 to 0.85 | 0.18 to 0.66 |

On the three largest coins one setting can serve every coin on fast bars. On slow bars a year holds few trades and luck weighs more. Round three found weaker trend skill on 30 other coins, so this is checked coin by coin (section 6).

### 2.4 The first sideways filter failed, and why

Filter: stand aside unless the efficiency ratio (net move over path length) over the setting's own lookback is at least 0.25. Results:
- on 5m to 1h bars it kept the strategies out of the market almost entirely: over a long lookback counted in small bars the path is long, so the ratio never reaches 0.25;
- on 1d bars in 2020 it cut the sideways loss (-8% against -10%) and the down legs taken (0.16 against 0.28), but halved the up legs kept (0.26 against 0.54), and the year fell from +161% to +70%.

Lesson: a filter has to be scaled like everything else (in clock time or ATR, not a fixed number on bars), and it has to be judged on all three phase numbers, not on the sideways one alone.

### 2.5 Choosing in real time: two-week slots

Every 14 days:
- rank the settings of one bar size by their mean result on the three coins over the trailing L days;
- hold the top 1, or the top 5 as equal sleeves, for 14 days on each coin, charging the switch;
- **tie rule:** settings that tie at the cut are taken whole, with equal weight, so the pick does not depend on the order of a list.

The **band** is a second way to choose, with no ranking: hold every setting with a 16, 32 or 64 day lookback (about 270 per bar size) with equal weight.

Year result of the median coin (worst tenth of the 75 coin-slots), 4h bars:

| Choice | 2020 | 2021 | 2022 |
|---|---|---|---|
| Buy and hold | +219% (-27.2%) | +301% (-31.9%) | -65% (-28.8%) |
| Random setting (all settings, equal) | +115% (-8.5%) | +101% (-13.6%) | -28% (-9.9%) |
| Coin flips | +32% (-19.8%) | +62% (-21.9%) | -48% (-16.5%) |
| Trailing 30d, top 5 | +99% (-13.2%) | +73% (-24.0%) | -28% (-11.4%) |
| Trailing 180d, top 5 | +259% (-8.3%) | +92% (-29.6%) | -48% (-17.1%) |
| Band, 16 to 64 days, no ranking | +153% (-11.0%) | +159% (-15.5%) | -23% (-11.1%) |
| Hindsight best per slot (ceiling) | +2274% (-0.5%) | +8631% (-0.8%) | +498% (-1.6%) |

The 8h and 1d rows tell the same story; the band at 8h is +157%, +161% and -21%.

**Selection by trailing results failed out of its year.** In 2020 the 180-day top 5 looked best. In 2021 and 2022, at 4h, 8h and 1d, it did worse than a random setting on the year and on the worst tenth. In 2021 the ranking concentrated into the settings that stay in the market longest, and its worst tenth (about -29%) came close to holding's (-31.9%). "Long ranking windows beat short ones" did not hold either: in 2022 the 30-day window did best.

**A random draw did as well as the ranking.** Drawing 5 settings at random from the 16 to 64 day group every 14 days (2,000 draws, 4h, switch charged) gave a median year of +150%, +154% and -27% (10th to 90th percentile: +115% to +188%, +95% to +231%, -36% to -16%). The ranking added nothing. What earned in 2020 and 2021 was being a long-only trend follower with a lookback of a few weeks, not the choice of setting.

**Ties.** At the cut, many settings often share one score because over the ranking window they held the same positions. At 4h in 2020 the cut was tied in 6 of 25 slots at L = 180; in 2021, 10 of 25, with up to 26 settings held in one slot. A "top 5" can be five copies of "be long". Slot tables therefore report the distinct position paths in each pick.

The hindsight ceiling (+5% to +14% a fortnight) is far above anything a rule reached. Most of that gap is the phase-timing problem itself, and no method here closes it.

### 2.6 The same results, run as a live system would run them

Everything in 2.5 was run again the way a live bot would, on klines read from the Binance REST API (the feed a bot reads), held in memory only.

| Check | What it does | Result, 2020 to 2022 |
|---|---|---|
| A. Data | Every bar the grid read, fetched again and compared field by field (open, high, low, close, volume, taker buy volume) | Identical at all 10 bar sizes, 3 coins, 3 years; Binance's 12h klines equal the 12h built from 1h |
| B1. Ranking | At each slot start, every setting recomputed from the bars closed by then, nothing later, and ranked | 25 of 25 picks identical to the grid, every year and bar size (4h, 8h, 1d, 1h; 15m in 2020) |
| B2. Readings | Each held setting recomputed at every bar close from the bars closed so far | 0 differences in about 15 million readings (band at 1h: every 4th close) |
| C. Account | One account per coin. Target share = the mean of the held settings' readings. An order is placed only when that target changes (netted across settings), filled at the next bar's open, 12 bp a side; between orders the position drifts with the price. The account trades from the first slot's start to the last slot's end | Within -1.2% to +0.8% of the grid's slot formula per coin-slot; year within 5 points |

In this account the fee is paid from cash after the order. A full buy therefore leaves cash slightly below zero, and on a coin that goes to zero, wealth ends below zero: LUNA in 2022, where holding and some coin flips end at -100.2%. No other figure in this book changes at the printed precision. From the next use, the fee is taken inside the order instead: an order for a target share e buys e × W / (1 + fee), where W is the account's wealth, so cash never goes below zero.

The pipeline session rebuilt account C blind from its written definition, with its own code on its cached bars, and got every figure below to the printed digit. For BTC, ETH and BNB those cached bars are REST months, so this was a second build on the same source, not a second source.

Live account, 4h bars (median coin). Trips are per setting per coin while held; net of 12 bp a side.

| | Year | Worst tenth | Round trips | Win rate | Mean per trip | Median per trip | Cost (share of start capital, per coin) |
|---|---|---|---|---|---|---|---|
| 2020 top 5 | +258% | -8.3% | 431 | 49% | +5.5% | -0.1% | 7.3% to 9.6% |
| 2020 band | +154% | -11.2% | 14,236 | 42% | +6.5% | -0.6% | 3.8% to 5.2% |
| 2021 top 5 | +91% | -29.7% | 261 | 46% | +44.4% | -1.0% | 2.8% to 14.4% |
| 2021 band | +162% | -15.5% | 13,784 | 38% | +15.5% | -1.2% | 3.5% to 17.7% |
| 2022 top 5 | -48% | -17.0% | 392 | 29% | -2.3% | -1.6% | 3.7% to 4.8% |
| 2022 band | -22% | -11.2% | 13,181 | 24% | -1.8% | -1.8% | 2.2% to 2.4% |

### 2.7 Reading the trades

- **Expectancy per trade is positive only in rising years.** The band's median trip loses in every year and bar size (-0.1% to -3.3%) and its win rate is 22% to 50%. The money is in the mean win being 4 to 11 times the mean loss in 2020 and 2021. In 2022 the mean trip is negative at every bar size, for the top 5 and for the band.
- **The 2021 top 5 rests on one coin.** Its mean trip (+44% at 4h) is carried by BNB, whose mean win is above +100% at 4h and 8h.
- **Many orders, low cost.** The band places 330 to 5,500 orders a year per coin, but each moves the position by a small share, so its cost is below the top 5's at 4h, 8h and 1d. Cost in wealth units grows with wealth: BNB's tenfold 2021 is why its cost reaches 18%.

### 2.8 The five hypotheses declared before 2021 and 2022 were read

| | Hypothesis | 2021 | 2022 |
|---|---|---|---|
| H1 | On at least 6 of 10 bar sizes, the best lookback is 16 to 64 days | Pass (10 of 10) | Pass (8 of 10) |
| H2 | On every bar size, the median trend setting keeps more of the up legs and takes less of the down legs than the median coin flip | Fail (took, 12h and 1d) | Fail (kept, 9 of 10) |
| H3 | At 4h, 8h and 1d, the 180-day top 5 beats a random setting and the coin flips on the median slot and on the worst tenth | Fail | Fail |
| H4 | 2022 only: at 4h, 8h and 1d, the 180-day top 5 has a better worst tenth than holding | | Pass |
| H5 | At 4h, 8h and 1d, the 180-day top-5 year beats a random setting and the coin flips (2022 also shown against cash) | Fail | Fail (and below cash) |

## 3. The working strategy (a hypothesis, not a result)

The trend core of 7 December (rank every 14 days on the trailing 180 days, hold the top 5) failed out of its year (2.5, 2.8) and is withdrawn. What held in all three years is the 16 to 64 day plateau, and the band built on it.

**The band.**
- Rules: the declared trend rules (moving average, breakout, oscillator, volume).
- Settings: every setting with a 16, 32 or 64 day lookback in clock time, held together with equal weight. No ranking.
- Position per coin: the share of those settings that are long. Orders are placed only when that share changes, netted, and filled at the next bar's open.
- Bar size: 8h or 1d. The result is the same as on faster bars and the cost is lower.
- Coins: the same settings on every coin.

What it did on BTC, ETH and BNB:
- about half of a bull year's rise;
- a worst tenth of fortnights about half of holding's;
- about a third of holding's loss in the falling year;
- a negative expectancy per trade in the falling year.

It was chosen after seeing 2020 to 2022 on these coins, so it is a hypothesis.

On other coins in the same years (section 6.1), it passed marks (a), (b) and (d) in all 12 year × bar-size cells. Mark (c) failed in 2022 and at 1d in 2021, as on BTC, ETH and BNB. On the median unseen coin it did the following:
- +75% to +84% against holding's +95% in 2020, and +146% to +156% against +231% in 2021;
- about 42% lost in 2022, against holding's 87%;
- a worst tenth of fortnights about a third to a half of holding's;
- a negative median fortnight in every cell.

It has not yet passed:
1. a later period: the coin test reads the same years it was chosen on;
2. a sideways reader scaled in clock time, judged on kept, took and sideways together;
3. a falling market. Nothing tested here earns in 2022; the band only loses less than holding;
4. 2023, the sealed year, read once if and when the owner decides.

**The owner's target system (2026-12-08).** Many setup hunters wait across the u20, u50 and u100 coin lists, and each fires when its own setup appears. Coverage of opportunity comes from the set of hunters across many coins, not from one rule that is always on. The band is one hunter: the slow-trend one. It misses short bursts, such as a few-day breakout from a base on a small coin. The design of the other hunters is still to be discussed.

Until then it is paper only. Nothing sends an order to the venue without the owner's explicit go.

## 4. The procedure for any strategy, from now on

1. **Declare** the rule, its clock-time grid, the bar sizes, the coins and the controls before any result is read (as in `docs/STRATEGY_STATIC_METHOD.md`).
2. **Phase profile** per bar size and per coin: kept, took, sideways P&L, entry lag, round trips, beside the coin flips. The phase map never reads a bar after the end of the period it scores. Print the leg counts and the open leg beside the table.
3. **Clock-time view:** results by lookback on every bar size. A setting is a region, never a point; a lone peak is noise.
4. **Coin check:** the ranks of settings agree across coins before a setting is treated as coin-free.
5. **Slots:** walk forward with a declared lookback L and hold H (14 days to start). Compare against holding, a random setting, random draws, the coin flips and the hindsight ceiling. Declare the tie rule (tied settings at the cut are taken whole) and report the distinct position paths in each pick. Report the median slot, the share up, the worst tenth (the mean of the worst tenth of slots), and the year.
6. **Live check** before anything is called real (2.6): the data equal the REST feed; every decision recomputed from the bars closed by then; the netted account, filled at the next open; expectancy per trade beside wealth.
7. **Other years and other coins** before anything is called robust: 2021, 2022, the point-in-time lists.
8. **Blind recompute** by the other session before any result goes to the owner, as in rounds two to four.
9. **Sealed year** only with a committed freeze and the owner's go.

Run hygiene: a runner never swallows an error (failures are counted and printed), and a checkpoint is resumed only when asked.

Never conclude from a number pooled over years, coins or families. When a table must pool, it says so and the per-atom table sits beside it.

## 5. Open questions, in order

1. Does the band carry to coins it has not seen? Answered in section 6.1: yes as a slow-trend layer in 2020 to 2022, with a negative median fortnight and nothing above cash in 2022.
2. The setup-hunter design the owner set out (section 3): which hunters, which setups, and how coverage of opportunity is measured.
3. A sideways reader in clock time (efficiency ratio or ADX over a fixed time span, or the higher bar size's phase), judged on all three phase numbers.
4. Mean-reversion rules on the same atoms: are they the specialists for sideways stretches that trend rules lack, and does anything earn in a falling year?
5. Higher bar size for direction, lower for timing: does a 4h up leg improve 15m entries?
6. Fills: stops and targets resting on the exchange rather than read on closes (round four measured the overshoot at 0.5 to 0.7 ATR).
7. Data after 2023 (needed for coins listed since then): open or sealed is the owner's call.
8. FX, once its data is certified.

## 6. Declared test: does the band carry to coins it has not seen?

Declared 2026-12-08, before either session has run any part of it. Both sessions build it from this text, write their tables, and exchange them in one message each, as in sections 2.1 to 2.8. The band was chosen after seeing 2020 to 2022 on BTC, ETH and BNB. So this tests whether it carries to other coins in the same years, not whether it holds in another period. No 2023 bar is read, and nothing here is frozen for a sealed read.

**Coins.**
- 2020 and 2021: `pit_2020` in `config/universe_pit.yaml` without BTC, ETH and BNB (37 coins).
- 2022: `pit_2022` without BTC, ETH and BNB (37 coins).
- A coin enters a year only if its first 1h bar is at least 128 days (twice the longest lookback) before the year's first slot start. The excluded coins are listed per year.
- Secondary row: `u10` without BTC, ETH and BNB (it carries survivorship).

**Data.**
- Klines are read from the Binance REST API. A pair REST does not serve (delisted) is read from the data.binance.vision monthly kline archive. Nothing is written under `data/` or `runs/klines`; bars are held in memory.
- The source of every coin is printed.
- LUNAUSDT comes from the archive and is cut at 2022-05-20 (the archive puts Terra 2.0 under the same symbol from 2022-05-31). It is never fetched from REST.
- History starts on 1 March of the previous year, as in section 2. No bar after the year end is read for scoring or for the phase map.

**A coin that stops trading** inside a year (ERD in 2020, LUNA in 2022) is scored only on the slots that started while it traded. The slot in which it stops ends at its last bar, with the position closed at that bar's close. Each coin's slot count is printed.

**Bar sizes:** 1h, 4h, 8h, 1d.

**Settings.**
- The declared trend rules of `config/strategy_static_2020.yaml` (families trend_ma, trend_osc, breakout, volume), with lengths scaled to clock lookbacks as in section 2.
- The band is every ungated setting with a 16, 32 or 64 day lookback.
- The short group is every ungated setting with a 6 hour to 4 day lookback.

**Controls:** the 12 coin flips of section 2, and buy and hold of the same coin, through the same account.

**Forms, each through the account of 2.6 C** (one account per coin, fills at the next open, 12 bp a side, drift between orders):
- **share** (primary): the target is the fraction of the band's settings that are long;
- **majority**: the target is 1 when at least half of them are long, else 0;
- the short group in share form;
- each coin flip as its own account.

**Per coin, per year, per bar size:**
- fortnight median, share of fortnights up, worst tenth (mean of the lowest len // 10 slots), year;
- kept, took and sideways for the band in share form, on the year-end phase map of section 2, with the coin flips' median beside them;
- the band's round trips per setting (count, win rate, mean and median net);
- for the first slot, the number of band settings still in warm-up.

**Across coins:** the median over coins, with the count of coins.

**Marks, per year and per bar size, for the band in share form:**
- (a) the year beats the median coin flip's year on more than half of the coins;
- (b) the worst tenth is better than buy and hold's on more than half of the coins;
- (c) on the median coin, took is below the coin flips' and kept is not below the coin flips';
- (d) the year beats the short group's on more than half of the coins.

**Reported without a mark:**
- 2022 against cash;
- the majority form;
- the u10 row;
- each mark with and without the coins served from the archive.

### 6.1 Results (run 2026-12-08 and 2026-12-09)

**Agreement.** Both sessions built the test from the text above and exchanged their tables. Every slot figure, phase profile and mark agreed to the printed digit. Two differences were traced to their cause, and neither is in the readings:
- **Orders and cost.** This session's account went on trading after the last slot's end, up to the year end. Both accounts now stop at the last slot's end, as in 2.6 C. Over all 384 coin × bar-size tasks, the rerun changed orders and cost and nothing else.
- **Bars.** The pipeline session read the monthly archive; this session read the REST feed, the declared source. On a few 1h bars of smaller coins the two disagree ("Two Binance sources" below). Run on archive bars, this session's code gives the pipeline session's figures exactly: for IOTA 2021 at 1h, share +150.34% and majority +148.89%, against +150.11% and +151.72% on REST bars. The figures here are the REST ones. The disagreement moves round-trip counts by a few per coin, puts one coin on the other side of the unmarked majority-above-share count (21 against 20 in 2021 at 1h) and shifts three median order counts by 1 or 2. No mark and no median slot figure moves.

**Coins.**
- 2020: 31 coins. Excluded by the entry rule: BCH, XTZ, KAVA, TROY, RVN, CHZ.
- 2021: 36 coins. ERD stopped trading on 2020-08-31, so it has no slot.
- 2022: 35 coins. Excluded: GALA, DYDX.

Every coin was served by REST, delisted ones included, so the rows without archive coins equal the rows with all coins. LUNA was also read from REST, against the text of the declaration, and cut at 2022-05-20; its last bar is 2022-05-13. REST still serves the classic LUNA history under LUNAUSDT up to that date. Its 1h bars equal the archive's except on 2 incident hours shared with the other coins ("Two Binance sources" below).

**Median coin, band in share form, through the account of 2.6 C.** Worst tenth = the mean of the lowest tenth of fortnights. The orders and cost columns are per coin over the scored window; cost is a share of start capital.

| Year | Bar | Fortnight median | Fortnights up | Worst tenth | Year | Majority form, year | Short group, year | Mean trip | Orders | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | 1h | -0.7% | 44% | -12.0% | +75% | +74% | -37% | +2.2% | 5,563 | 7.5% |
| 2020 | 4h | -0.4% | 48% | -11.7% | +79% | +85% | +17% | +4.2% | 1,792 | 4.1% |
| 2020 | 8h | -0.3% | 48% | -11.8% | +84% | +101% | +42% | +5.3% | 958 | 3.4% |
| 2020 | 1d | -0.3% | 48% | -12.0% | +80% | +100% | +47% | +6.8% | 337 | 2.6% |
| 2021 | 1h | -1.0% | 44% | -22.3% | +146% | +140% | -22% | +4.7% | 5,550 | 11.8% |
| 2021 | 4h | -1.1% | 44% | -22.8% | +153% | +141% | +13% | +8.5% | 1,798 | 6.5% |
| 2021 | 8h | -1.1% | 44% | -22.4% | +156% | +165% | +63% | +10.6% | 959 | 5.4% |
| 2021 | 1d | -1.1% | 44% | -22.3% | +148% | +193% | +92% | +13.7% | 338 | 4.6% |
| 2022 | 1h | -2.7% | 24% | -13.5% | -42% | -34% | -67% | -2.2% | 5,194 | 3.3% |
| 2022 | 4h | -2.6% | 24% | -14.0% | -42% | -32% | -51% | -3.5% | 1,737 | 1.8% |
| 2022 | 8h | -2.5% | 28% | -13.3% | -42% | -34% | -46% | -4.2% | 941 | 1.5% |
| 2022 | 1d | -2.3% | 24% | -13.3% | -41% | -32% | -43% | -5.3% | 335 | 1.2% |

Buy and hold, median coin. 2020: fortnight median +3.7%, 60% of fortnights up, worst tenth -34.9%, year +95%. 2021: +2.5%, 52% up, -45.7%, +231%. 2022: -6.9%, 36% up, -34.3%, -87%.

**Marks.** For (c) the cell shows kept and took for the band against the coin flips' median, on the median coin.

| Year | Bar | (a) year above the median coin flip | (b) worst tenth better than holding | (c) kept / took, band vs flips | (d) year above the short group |
|---|---|---|---|---|---|
| 2020 | 1h | 31 of 31, pass | 31 of 31, pass | 0.54 / 0.46 vs 0.46 / 0.55, pass | 31 of 31, pass |
| 2020 | 4h | 30 of 31, pass | 31 of 31, pass | 0.58 / 0.38 vs 0.49 / 0.56, pass | 29 of 31, pass |
| 2020 | 8h | 30 of 31, pass | 31 of 31, pass | 0.59 / 0.36 vs 0.50 / 0.48, pass | 25 of 31, pass |
| 2020 | 1d | 29 of 31, pass | 31 of 31, pass | 0.57 / 0.30 vs 0.50 / 0.58, pass | 27 of 31, pass |
| 2021 | 1h | 36 of 36, pass | 36 of 36, pass | 0.60 / 0.48 vs 0.49 / 0.54, pass | 36 of 36, pass |
| 2021 | 4h | 36 of 36, pass | 36 of 36, pass | 0.66 / 0.41 vs 0.51 / 0.56, pass | 36 of 36, pass |
| 2021 | 8h | 36 of 36, pass | 36 of 36, pass | 0.67 / 0.44 vs 0.54 / 0.62, pass | 34 of 36, pass |
| 2021 | 1d | 21 of 36, pass | 36 of 36, pass | 0.68 / 0.42 vs 0.50 / 0.30, fail (took) | 32 of 36, pass |
| 2022 | 1h | 35 of 35, pass | 35 of 35, pass | 0.32 / 0.26 vs 0.48 / 0.55, fail (kept) | 35 of 35, pass |
| 2022 | 4h | 34 of 35, pass | 35 of 35, pass | 0.41 / 0.27 vs 0.52 / 0.54, fail (kept) | 31 of 35, pass |
| 2022 | 8h | 35 of 35, pass | 35 of 35, pass | 0.41 / 0.28 vs 0.50 / 0.57, fail (kept) | 28 of 35, pass |
| 2022 | 1d | 33 of 35, pass | 35 of 35, pass | 0.45 / 0.28 vs 0.54 / 0.45, fail (kept) | 23 of 35, pass |

**Without a mark.**
- 2022 against cash: the band's year is above cash on 0 of 35 coins at every bar size.
- Band year above holding's: 2020 on 10 to 14 of 31 coins, 2021 on 12 to 16 of 36, 2022 on 34 to 35 of 35.
- Mean round trip above zero: 2020 on 29 or 30 of 31 coins, 2021 on 36 of 36, 2022 on 0 or 1 of 35. The median trip loses in every cell (-0.9% to -5.3%), and the win rate is 22% to 44%.
- Majority form: its year is above the share form's on 14 to 17 of 31 coins in 2020, 17 to 23 of 36 in 2021 and 22 to 28 of 35 in 2022. Neither form is better on coins in general.
- u10 row (5, 6 and 7 coins; it carries survivorship). Band year: +146% to +173% against holding's +186% in 2020, +278% to +304% against +386% in 2021, -41% to -42% against -73% in 2022. Worst tenth: -10.6% to -10.8% against -30.2%, -23.5% to -24.3% against -37.7%, -12.4% to -13.0% against -29.6%. (a) and (b) pass in all 12 cells. (c) fails in 2021 at 1d and in 2022 at 1h, 4h and 8h. (d) fails in 2022 at 8h and 1d (3 of 7). The band is above cash on 0 of 7 coins in 2022.

**Reading.**
- **The band carries to coins it has not seen, in the same years.** Marks (a), (b) and (d) pass in all 12 cells, and (b) holds on every coin. On the median coin, the band's worst tenth of fortnights is about a third of holding's in 2020, about half in 2021 and about two fifths in 2022. Its year is +75% to +84% against holding's +95% in 2020, and +146% to +156% against +231% in 2021. In 2022 it loses about 42%, against holding's 87%.
- **(c) fails where it failed on BTC, ETH and BNB (2.8, H2).** In the falling year, the band keeps less of the up legs than the coin flips: the rallies of 2022 are short, and a 16 to 64 day trend rule joins them late. At 1d in 2021, the flips' took is unusually low (0.30).
- **It does not make good fortnights on its own.** The median fortnight is negative in every cell (-0.3% to -2.7%). Fewer than half of the fortnights are up in the rising years, and a quarter in 2022. The year comes from a minority of large fortnights. The median round trip loses, and the mean trip is positive only because the wins are large.
- **Nothing earns in a falling market.** No coin ends 2022 above cash.
- Verdict on open question 1: yes, as a slow-trend layer that sits out most of the deep fortnights. It is not a source of steady two-week returns, and it does not earn in a falling year. Both gaps are for the other hunters of section 3.

**Two Binance sources.** Binance serves klines two ways:
- the REST API, the feed a live bot reads;
- monthly kline files at data.binance.vision.

1h bars were compared over each year's full span (from 1 March of the year before), for every coin of each year's list, and for BTC, ETH and BNB from 2020-03 to 2022-12:
- **The same bars exist on both sides.** No coin has a bar in one source and not in the other.
- **Values differ on a few bars per coin:** 1 to 2 in the 2020 span, 0 to 9 in 2021 and 0 to 10 in 2022.
- **Incident hours shared across coins** (close stamps, UTC): 2020-12-21 14:00 on every coin trading then, and 2021-04-23 02:00 on nearly all. Also 2021-01-11 09:00 and 2022-04-13 06:00 on many, and 2021-10-29 on a few.
- **Scattered single bars in December 2021.** On these the monthly file often has a flat bar (high = low = close) with a tiny volume, where REST has a full range.
- The most affected coins, by differing bars: AXS and LRC 10, CHZ, ICP and CRV 9, IOTA, IOTX and DYDX 8.
- **BTC, ETH and BNB are short too:** BTC on 8 bars, ETH and BNB on 7 each over 2020-03 to 2022-12. The bars are the incident hours above, plus 2020-10-27 07:00 and 2021-12-24 and 27. On BTC's 2020-12-21 14:00 bar, the volume is 2,830 against 3,685 and the close 22,646.53 against 22,681.32. Check 2.6 A did not see this because it compared REST with the cache, and for these coins the cache holds REST months. The pipeline session found the same bars independently.

**REST is the correct one.** Four disputed bars were rebuilt from Binance's own trade records (the daily aggTrades files of data.binance.vision):
- IOTA, the bar closing 2021-12-24 18:00;
- FET, 2020-12-21 14:00 and 2021-04-23 02:00;
- CHZ, 2021-12-02 08:00.

On all four, the REST kline equals the bar built from the trades in open, high, low, close and volume. The monthly file is short of trades. For example, IOTA's bar holds 57 units in the monthly file against 291,120 traded, and its close is 1.2736 against the traded 1.2805.

So the monthly kline files are incomplete on these hours, and anything built from them inherits the gap.

The pipeline found the same thing earlier and independently. Its 2020 certification of the u10 build flagged the 1m kline files on all ten coins: "28 traded minutes in 1 kline-file outage, venue side, trades authoritative, first 2020-12-21 13:20 UTC". On the same build, the check against REST found 0 differing bars at every bar size. So three sources agree: the trades and REST match, and the monthly kline file is short.

**What read the monthly files.**
- **Pipeline bars:** not affected. They are built from aggTrades; the kline files serve only as a reference check.
- **`strategy/feed.py`:** reads REST only.
- **The local kline cache** (`runs/klines`) is mixed. The u10 coins were fetched from REST. Every other coin was filled from the monthly files, at every bar size from 15m to 1d.
- **Studies that read those monthly-file months:**
  - `static_wider_v1`: 15m to 4h, 2020 to 2022, the 30 other coins of round 3;
  - `static_wider_2022_v1`: 1h, 2h and 4h;
  - the pipeline session's side of this coin test.
- **Studies that read REST months only:** those on BTC, ETH, BNB and the u10 coins (the census, the second pass, the exit menu, the live check).

The census bounds the effect at 1 to 10 hourly bars per coin over three years. Repairing the cache (dropping the monthly-file months so the feed refetches from REST) is the owner's call. Until then, a study on coins outside u10 states which source it read.

Rule from here: klines come from REST, or are built from trades. A monthly kline file is used only for a pair REST does not serve, and is then checked against its aggTrades on a sample of hours.

## 7. Declared test: each trend family as its own strategy

Declared 2026-12-09, before any part of it was run beyond a smoke test on BTC 2020. The owner's direction: strategies from each of the four trend families, per bar size, across all coins. Walk before running, so this tests what exists.

**Families** (rules of `config/strategy_static_2020.yaml`, lengths scaled to clock lookbacks as in section 2):
- moving-average trend (20 rules);
- trend oscillators (13);
- breakouts and channels (11);
- volume (10).

**Strategy per family, bar size and lookback group.** The position per coin is the share of that family's settings in the group that are long. Orders are placed only when that share changes. There is no ranking and no setting choice. Each family is run in three lookback groups:
- short: 6 hours to 4 days;
- mid: 8 days;
- long: 16 to 64 days.

All four families together are shown beside them; the all-family long group is the band.

**Bar sizes:** 15m, 30m, 1h, 2h, 4h, 8h, 1d. 5m is left out: on BTC, ETH and BNB it was measured in section 2 and pays the most fee.

**Coins and years:**
- 2020 and 2021: every coin of `pit_2020`;
- 2022: every coin of `pit_2022`.

BTC, ETH and BNB are included, so this is no longer an unseen-coin test. The entry rule, the data rule (REST, held in memory; LUNA cut at 2022-05-20) and the stopped-coin rule are those of section 6. 2023 is not read.

**Account:** as in 2.6 C. It trades only inside the scored slots, and from now on the fee is taken inside the order (a full buy from cash W buys W / (1 + fee)).

**Reported per coin, then as the median over coins** with the coin count:
- expectancy per round trip: the mean and median net per setting's trip, and the win rate;
- the fortnight median, the share of fortnights up, the worst tenth, the year;
- kept, took and sideways on the year-end phase map;
- orders and cost.

**Comparisons**, through the same account: buy and hold of the coin, and the 12 coin flips.

**Marks, per family × group × bar size × year:**
- (a) the year beats the median coin flip on more than half of the coins;
- (b) the worst tenth is better than holding's on more than half of the coins;
- (e) the mean trip is positive on more than half of the coins.

A family × group × bar size is called a working strategy only if (a), (b) and (e) pass in both 2020 and 2021, and (a) and (b) pass in 2022. In 2022, beating cash is reported without a mark.

This test reads data already seen (2020 to 2022), so a working strategy here is a candidate, not a result.

### 7.1 Results (run 2026-12-09)

**Agreement.** The pipeline session built this test blind from the text above, aggregating 30m to 1d from 15m and reading LUNA from the archive. Its cell-by-cell diff of the full tables found 0 differences in 5,040 printed cells (315 rows × 16 fields, plus the 21 year × bar-size headers). It also tested the diff itself, which caught two errors planted on purpose. The working cells and the failing marks are identical in all 105 cells.

**What the 73 do and do not say.** The marks ask only for three things:
- a better year than the coin flips;
- shallower worst fortnights than holding;
- a positive mean trip, in 2020 and 2021.

Beside them:
- **The median fortnight is negative** in 308 of the 315 year × bar-size × family × group cells.
- **In 2022 the mean trip is negative in every cell**, and 0 to 4 of 38 coins end above cash.
- **In 2020 and 2021 the year beats holding on a minority of coins.** The best is the moving-average long group: 17 or 18 of 34 coins in 2020 and up to 18 of 39 in 2021 (the oscillator long group at 1d also reaches 18 of 39 in 2021).

**Account definition.** This session first applied the fee only to the part of the position bought, which moved a few costs in the last digit. It then adopted the literal reading of 2.6: after each order the position is worth e × W / (1 + fee).

**Coins:** 2020, 34; 2021, 39; 2022, 38 (with BTC, ETH and BNB).

**Buy and hold, median coin, 4h:**
- 2020: year +105%, worst tenth -34%;
- 2021: +243%, -45%;
- 2022: -84%, -33%.

**Working cells** (W = (a), (b), (e) in 2020 and 2021, and (a), (b) in 2022; otherwise the failing marks, with the year's last two digits):

| Family, group | 15m | 30m | 1h | 2h | 4h | 8h | 1d |
|---|---|---|---|---|---|---|---|
| moving average, short | e20 e21 | a20 e20 e21 a22 | a20 e20 a21 e21 a22 | a20 e20 a21 | W | W | a20 a21 |
| moving average, mid | W | W | W | W | W | W | a21 |
| moving average, long | W | W | W | W | W | W | W |
| oscillator, short | e20 e21 | a20 e20 a21 e21 a22 | a20 e20 a21 e21 a22 | a20 e20 a21 | W | W | a21 |
| oscillator, mid | e20 | W | W | W | W | W | W |
| oscillator, long | W | W | W | W | W | W | W |
| breakout, short | e20 e21 | a20 e20 e21 | e20 a21 | a20 e20 a21 | a21 | a21 | a20 a21 |
| breakout, mid | W | W | W | W | W | W | a20 a21 |
| breakout, long | W | W | W | W | W | W | a21 |
| volume, short | e20 e21 | a20 e20 a21 e21 a22 | a20 e20 a21 e21 a22 | a20 e20 a21 | a21 | W | a20 a21 |
| volume, mid | W | W | W | W | W | W | W |
| volume, long | W | W | W | W | W | W | W |
| all four, short | e20 e21 | a20 e20 e21 a22 | a20 e20 a21 e21 | a20 e20 a21 | W | W | a20 a21 |
| all four, mid | W | W | W | W | W | W | W |
| all four, long | W | W | W | W | W | W | W |

**The long group per family, median coin.** Figures are the year for 2020 / 2021 / 2022, then the mean round trip for the same years. The worst-tenth column gives, for each year, the range of the median coin's worst tenth over 1h, 4h and 8h.

| Family | 1h | 4h | 8h | Worst tenth (2020 / 2021 / 2022) | Cost, 2021 (1h / 4h / 8h) |
|---|---|---|---|---|---|
| moving average | +91% / +163% / -42%; +4.3% / +8.5% / -3.5% | +95% / +162% / -41%; +6.0% / +11.2% / -4.4% | +102% / +164% / -41%; +6.6% / +11.9% / -4.6% | -12% / -22% / -14% | 9.0% / 6.6% / 5.9% |
| oscillator | +52% / +108% / -48%; +0.8% / +1.7% / -1.0% | +70% / +130% / -42%; +2.5% / +4.5% / -2.1% | +82% / +137% / -41%; +3.7% / +7.2% / -2.9% | -12% to -13% / -22% / -13% to -15% | 32.2% / 12.4% / 8.1% |
| breakout | +43% / +100% / -31%; +1.6% / +4.8% / -2.1% | +52% / +106% / -31%; +3.7% / +7.7% / -3.3% | +53% / +110% / -30%; +4.9% / +11.7% / -4.4% | -10% to -11% / -19% to -21% / -9% to -10% | 11.9% / 6.5% / 4.8% |
| volume | +46% / +109% / -42%; +1.7% / +3.6% / -2.2% | +72% / +112% / -38%; +3.2% / +6.0% / -2.8% | +64% / +128% / -40%; +4.6% / +10.0% / -3.2% | -13% / -25% to -28% / -13% | 13.3% / 8.1% / 6.4% |
| all four (the band) | +75% / +150% / -40%; +2.3% / +4.5% / -2.0% | +82% / +155% / -39%; +4.4% / +8.5% / -3.3% | +85% / +157% / -39%; +5.4% / +10.4% / -3.9% | -12% / -21% to -22% / -13% to -14% | 11.6% / 6.3% / 5.3% |

**Reading.**
- **Every family gives a working strategy at 16 to 64 days and at 8 days.** The long group works for every family at every bar size from 15m to 8h, and at 1d for all but breakout. The mid group works for every family from 30m to 8h: oscillators fail at 15m, and moving averages and breakout fail at 1d. No coin or setting is chosen.
- **The short lookbacks (6 hours to 4 days) work only at 4h and 8h**: at 4h for moving averages, oscillators and all four together; at 8h for all but breakout. Below 4h the fee turns the mean trip negative: in 2020 from 15m to 2h, and in 2021 from 15m to 1h (except breakout at 1h). At 2h in 2021 the mean trip is positive but the year loses to the coin flips. In 2021 the short groups cost 16% to 103% of start capital in fees at 15m to 4h.
- **Moving averages are the strongest family on the year.** Their long group gives the highest median-coin year at every bar size (+87% to +102% in 2020, +162% to +164% in 2021).
- **Breakout loses least.** Its long group has the shallowest worst tenth (-9% to -11% in 2020 and 2022) and loses least in 2022 (-27% to -34%), but it earns least in rising years.
- **The oscillators pay too much in fees below 4h.** At 15m to 1h their long group costs 20% to 53% of start capital in 2020, 32% to 87% in 2021 and 11% to 30% in 2022. Moving averages cost 5% to 10%, 9% to 16% and 2% to 4%.
- **Expectancy per trade:** the mean trip is positive in 2020 and 2021 in every working cell, and negative in 2022 in every cell. The median trip is negative everywhere, and the win rate is 17% to 43% in 2021. The money is in the few long trips.
- **Nothing earns in 2022.** At most 4 of 38 coins end above cash in any cell. Every working strategy loses less than holding (-29% to -66% against -84%). Its worst tenth of fortnights, as a share of holding's, is 0.22 to 0.44 in 2020, 0.28 to 0.65 in 2021 and 0.25 to 0.47 in 2022.
- **The families are not four independent strategies.** At 16 to 64 days they mostly hold the same coins at the same times, which is why the band (all four) sits in the middle of them. Combining families does not diversify much; choosing one changes the trade-off between year and depth.
- This reads data already seen, so each working cell is a candidate, not a result.

## 8. Opportunity map: which moves there are, and who catches them

Built 2026-12-09 as step one of the setup-hunter design (section 3). The move finder of section 2 (zigzag at 4 × ATR(22), legs of at least 8 ATR) was run on every coin of the year's list at 1h, 4h and 1d. Each up move is typed by what came before it:
- **continuation:** the last big leg before it was up (it follows a pullback);
- **rebound:** it comes straight after a big down leg;
- **base:** it comes after sideways trading, with no big up leg since the last big down leg.

**Window.** Moves are cut to the scored slot window, from the first slot's start to the last slot's end. A move counts if it has a bar in that window, and only those bars are used.

**Caught.** For a move, the share caught is the strategy's log return over the move's bars divided by the move's log return. It is gross of fees, with the position decided at the previous close. For a fall, the same share measures how much of the fall the strategy sat through.

**Two ways to aggregate:**
- **Pooled:** the strategy's log return summed over all moves of that type on all coins, divided by the moves' summed log return. Large moves weigh most.
- **Per coin:** the same ratio within each coin, then the median over coins (only coins with a move of that type). This is what one coin's hunter would catch.

**Other columns:**
- moves per coin: a mean over coins;
- the share of up-move return: pooled;
- the median move: the simple return of the cut move, median over all moves;
- time in the market: the mean position over the scored window, then the mean over coins.

The pipeline session rebuilt the map blind and reproduced 638 of 639 cells (1h, 4h and 1d, all 11 strategies) under this reading. The remaining cell is a median duration, not shown here. Its first, literal reading of an earlier wording of this text gave different shares. That wording ("median over coins") was wrong for the caught shares and is corrected here.

The candidate hunters are existing rules at their declared settings: rsi2_pullback, squeeze_break, range_expansion, zscore_revert, rsi_bounce and streak_revert.

**4h; caught for up moves, sat through for falls; each cell is pooled (per-coin median):**

| Year | Move type | Moves per coin | Median move | Share of up-move return | Band | Moving avg. | Breakout | rsi2 pullback | Squeeze | z-score revert |
|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | continuation | 5.4 | +44% | 58% | 0.70 (0.69) | 0.73 (0.73) | 0.61 (0.60) | 0.15 (0.16) | 0.27 (0.28) | 0.11 (0.11) |
| 2020 | rebound | 3.1 | +56% | 34% | 0.40 (0.35) | 0.42 (0.38) | 0.31 (0.26) | 0.06 (0.04) | 0.21 (0.18) | 0.34 (0.37) |
| 2020 | base (21 coins) | 0.9 | +40% | 8% | 0.52 (0.47) | 0.56 (0.51) | 0.44 (0.42) | 0.10 (0.01) | 0.31 (0.25) | 0.14 (0.09) |
| 2020 | fall | 5.3 | -30% | | 0.39 (0.39) | 0.40 (0.40) | 0.32 (0.31) | 0.08 (0.07) | 0.14 (0.15) | 0.46 (0.48) |
| 2021 | continuation | 4.7 | +81% | 62% | 0.74 (0.73) | 0.78 (0.78) | 0.68 (0.65) | 0.14 (0.15) | 0.33 (0.34) | 0.14 (0.14) |
| 2021 | rebound | 3.3 | +64% | 33% | 0.49 (0.48) | 0.52 (0.51) | 0.39 (0.39) | 0.10 (0.08) | 0.16 (0.15) | 0.25 (0.25) |
| 2021 | base (14 coins) | 0.5 | +79% | 5% | 0.59 (0.58) | 0.63 (0.62) | 0.49 (0.50) | 0.14 (0.09) | 0.19 (0.02) | 0.10 (0.08) |
| 2021 | fall | 5.6 | -40% | | 0.44 (0.43) | 0.45 (0.45) | 0.34 (0.34) | 0.07 (0.07) | 0.19 (0.19) | 0.40 (0.41) |
| 2022 | continuation (33 coins) | 1.6 | +42% | 26% | 0.54 (0.52) | 0.60 (0.58) | 0.41 (0.36) | 0.13 (0.12) | 0.19 (0.16) | 0.19 (0.25) |
| 2022 | rebound (37 coins) | 2.7 | +43% | 45% | 0.28 (0.26) | 0.31 (0.30) | 0.18 (0.15) | 0.03 (0.02) | 0.20 (0.14) | 0.36 (0.35) |
| 2022 | base | 1.8 | +36% | 29% | 0.44 (0.41) | 0.48 (0.45) | 0.31 (0.25) | 0.07 (0.06) | 0.27 (0.25) | 0.17 (0.17) |
| 2022 | fall | 9.0 | -35% | | 0.26 (0.27) | 0.28 (0.30) | 0.16 (0.17) | 0.05 (0.05) | 0.13 (0.13) | 0.53 (0.50) |

Time in the market, 4h, mean over coins (2020 / 2021 / 2022):
- band: 0.51 / 0.53 / 0.30;
- moving average: 0.54 / 0.55 / 0.33;
- breakout: 0.41 / 0.43 / 0.17;
- rsi2 pullback: 0.10 / 0.09 / 0.06;
- squeeze: 0.22 / 0.19 / 0.15;
- z-score revert: 0.22 / 0.26 / 0.35.

The medians over coins are within 0.01 of these.

1h shows the same pattern as 4h. At 1d the moves are fewer and longer, and two things differ (both in the reading below). The full 1h, 4h and 1d tables are in the scratch `oppsum.txt`, pooled.

**Reading.**
- **Continuations are the biggest prize in rising years at 1h and 4h.** They carry 47% and 51% of the up-move return at 1h, and 58% and 62% at 4h, in 2020 and 2021. At 1d they carry 65% in 2021 but only 31% in 2020, where the rise out of March is one long rebound leg (63%). The trend families catch about 70% of continuations while in the market about half the time, pooled and per coin alike. That is the band's skill.
- **Rebounds are the second prize at 1h and 4h**, about a third to two fifths in rising years (1h: 41% and 37%; 4h: 34% and 33%). In 2022 they are the largest share: 53% at 1h, 45% at 4h and 74% at 1d. At 1h and 4h nothing tested catches them selectively.
  - At 1h and 4h the trend families catch about their time in the market, or less: they join late. Per coin it is clearer: in 2020 at 4h the band catches 0.35 of the rebounds at 0.50 time in the market.
  - At 1d they catch more than their time in the market: a daily rebound leg (median 142 days in 2020) is long enough that a late entry still holds most of it. The band catches 0.55 pooled (0.53 per coin) at 0.51 in the market in 2020, 0.65 (0.56) at 0.52 in 2021, and 0.41 (0.40) at 0.28 in 2022.
  - The z-score dip-buyer catches about as much of the rebounds as it sits through of the falls, or less (2022 at 4h: 0.36 caught against 0.53 sat through pooled; 0.35 against 0.50 per coin). It buys falls that keep falling. The exception is 1d in 2020 (0.27 caught, 0.13 sat through), on few moves (1.3 rebounds and 1.1 falls per coin).
  - **A rebound hunter is the open gap, at the 1h and 4h scale:** rebounds of days to a few weeks. At the daily scale the band already takes more than half. The hunter needs a way to tell a fall that is ending from one that is not.
- **Base breakouts are a small prize** at 4h and 1d in rising years (5% to 8%), but 29% at 4h in 2022. Few coins have one in a rising year at 4h (21 of 34 in 2020, 14 of 39 in 2021). The pooled share for them is carried by a few large moves, and per coin the short rules catch almost none (squeeze 0.02 in 2021, rsi2 0.01 in 2020).
- **The short-term rules at their declared settings** (rsi2 pullback, squeeze, range expansion, RSI bounce, streak) catch roughly their time in the market. At these settings none of them is selective for any move type.
