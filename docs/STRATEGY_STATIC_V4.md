# Static layer, round four: entries and exits

**Status (2026-11-29).** This round follows `docs/STRATEGY_STATIC_V3.md`. Crypto, long or cash, ten coins, 12 basis points a side, 5m to 4h, one setting for every coin. Each textbook rule is used as an entry only, ended by one of seven fixed exits, and set beside its own exit. The declaration is `config/static_exits_v1.yaml`. The pipeline session reviewed it before the run and recomputed all 58,777,490 round trips blind from its words: the trade counts and every time stamp matched, and the results agreed to within 5e-8. The three years 2020 to 2022 had been read before, so everything here is a hypothesis. 2023 is still not fetched or read.

## The short version

1. **On their own, the entries have almost no timing.** Enter when a rule turns on and leave 12 or 48 bars later, with no price exit. Then 11 of 936 entry-and-horizon tests carry the timing mark, about the rate luck gives; none of the 168 random-entry tests do. At 48 bars the typical rule's trade earns what a random entry earns: at 4h +4.1% / +6.3% / -2.3% per trade against +4.5% / +7.3% / -2.8% for the coin flips.
2. **Below 1h, the timing there is belongs to mean reversion.** Six of the seven entries with timing at 5m to 30m are mean-reversion rules: buy a dip, out within hours. This matches round three, where mean reversion was the family that kept its timing on 30 other coins.
3. **One entry carries across the menu: the short pullback in an uptrend (`rsi2_pullback`) at 30m.** Four of its seven exits pass the three-year rule: out after 12 bars, the 3 ATR trailing stop, and both target-and-stop brackets. The median of its seven exits ended the years at 1.87 / 2.64 / 0.73, against 0.93 / 1.44 / 0.61 with its own exit, which fails the rule. With its own exit the same rule passed at 1h and 2h in round three. It is up over the three years on 5 of the 8 coins with full history, and it still lost money in 2022.
4. **The best general exit is a wide trailing stop, and that is not timing.** At 1h to 4h, a 5 ATR trailing stop lifts the typical rule's rising years: at 4h 2.96 / 5.96 / 0.60, against 2.45 / 4.65 / 0.66 with its own exit. The coin-flip entries get a lift of similar size, smaller in 2020 and larger in 2021: to 2.33 / 5.11 / 0.50 from 2.20 / 3.43 / 0.45. A wide trail holds longer in a rising market. By the declared verdict, no exit helps any rule family at 1h or 2h. At 4h two help mean reversion: out after 12 bars, and the 3 ATR trail.
5. **Below 30m, exits that "help" turn heavy losses into smaller losses.** At 5m and 15m a fixed exit beats the rule's own exit for most moving-average, channel and volume rules, before costs as well as after, because the rule's own exit trades too often. Every one of them still loses money: the typical 5m rule ends every year at 0.3 or below with any exit.
6. **Target-and-stop brackets give the win rate and give up the expectancy.** A 1.5 ATR target with a 3 ATR stop wins 51% to 58% of trades at every timeframe. Its trades still lose money after costs below 2h, and earn +0.3% at 4h. The 3 ATR target with a 1.5 ATR stop ends on the stop in 54% to 61% of trades.
7. **A stop read on closes costs about half an ATR per stopped trade, and it is the close, not the gap.** Stopped trades fill 0.5 to 0.7 ATR beyond the stop level. Nearly all of that distance is already in the close that triggered the exit, not in the move to the next open. A stop order resting on the exchange would fill nearer its level. Targets fill 0.6 to 0.7 ATR beyond the level, in the trade's favour. A bar's high reached the target in 35% to 60% of bracket trades, and in 4% to 10% of trades it did so without the trade ending there; those trades lost 0.4% to 2.8%. Limit and stop orders are therefore worth measuring on finer bars. Nothing here books those fills.
8. **Measured in ATR, trades look the same at every timeframe.** That makes one setting comparable across coins and timeframes; whether it is usable on all of them is a separate result, not shown here. A moving-average or channel rule's typical winner first falls about 0.5 ATR below its entry, and one winner in ten falls more than 1.4 to 1.8 ATR; for oscillator and volume rules it is about 1.1 ATR. Random entries' winners fall further, about 1.9 to 2.0 ATR. A 3 ATR level is 1.1% of price at 5m, 2.0% at 15m, 2.9% at 30m and 4.1% at 1h, so the owner's 1% to 5% intraday goal is a move of about 3 ATR at 5m to 1h.
9. **No rule-and-exit book reaches +1% on as many days as holding the ten coins.** Holding reached it on 45% / 53% / 38% of days. The best of all 4,416 books came within about a point of that in each year (45% / 52% / 37%). The best were wide trails at 1h to 2h, at about 33% / 41% / 24%, with fewer -1% days than holding. The brackets give the fewest losing days and the fewest goal days. How often the goal is met follows the year more than the strategy, as expected.

10. **Where the textbook entries differ from random ones is in falls, not rises.** The pipeline session scored every trade against the moves found by its move finder (`review/`). At every timeframe the textbook entries catch about the same share of rises as random entries, 0.4 to 0.6, and get in later. They take about 0.37 to 0.42 of a fall, where random entries take 0.53 to 0.58. The menu exits lift random entries almost as much as real ones.

**What this adds up to.** At 1h to 4h, these rules make most of their money by being in a rising market, and the exit decides how much of that market they keep, not whether they beat it. The value that remains in the entry itself is small. It is concentrated in buying short dips inside an uptrend, where a quick or bracketed exit suits it better than the rule's own exit. For a quick-money lane that is the only lead this round. It is a hypothesis for 2023 or for forward paper trading, and nothing here supports calibrating exits per coin yet.


## The diagnosis, one row per timeframe

Counts are over the 78 textbook entries of a timeframe, with the 14 control entries in brackets. *Typical trade* is the median entry's result per round trip after costs, in basis points, for 2020 / 2021 / 2022: first with the rule's own exit, then the median over the seven menu items.

| Timeframe | Entries with timing at 12 bars | At 48 bars | Entries that carry | Exits that help a family | Exits that help the controls | Typical trade, own exit, bp | Typical trade, menu median, bp |
|---|---|---|---|---|---|---|---|
| 5m | 2 (0) | 1 (0) | 0 (0) | moving-average rules: time48; channels and breakouts: time48; channels and breakouts: trail5; volume and order flow: time48; volume and order flow: trail5; volume and order flow: pct5 | 0 | -24 / -20 / -26 | -21 / -20 / -28 |
| 15m | 1 (0) | 1 (0) | 0 (0) | trend oscillators: time12; channels and breakouts: time12; channels and breakouts: trail3; channels and breakouts: trail5 | 0 | -19 / -8 / -29 | -14 / -8 / -33 |
| 30m | 1 (0) | 1 (0) | 1 (0) | trend oscillators: trail3; channels and breakouts: trail3; volume and order flow: trail3 | 0 | -10 / +13 / -32 | +15 / +25 / -38 |
| 1h | 0 (0) | 1 (0) | 0 (0) | none | 0 | +22 / +73 / -34 | +77 / +61 / -58 |
| 2h | 1 (0) | 0 (0) | 0 (0) | none | 0 | +90 / +166 / -50 | +191 / +112 / -79 |
| 4h | 2 (0) | 0 (0) | 0 (0) | mean reversion: time12; mean reversion: trail3 | 0 | +203 / +370 / -60 | +334 / +175 / -91 |

## Is there value in the entry?

The two time-stop items have no price exit: enter when the rule turns on, leave 12 or 48 bars later. The shift test slides those same entries to other dates of the same year. An entry *has timing* at a horizon when that item carries the skill mark of the three-year rule (the three yearly p-values combined at most 0.01, and the 2022 p-value at most 0.2). The yearly columns are the share of entries with p at most 0.10 in that year, where 10% is luck.

| Timeframe | Family | Entries | Timing at 12 bars | p <= 0.10 in 20 / 21 / 22 | Per trade, bp | Timing at 48 bars | p <= 0.10 in 20 / 21 / 22 | Per trade, bp |
|---|---|---|---|---|---|---|---|---|
| 5m | Moving-average rules | 30 | 0 | 7% / 10% / 7% | -22 / -20 / -25 | 0 | 0% / 3% / 3% | -19 / -12 / -28 |
| 5m | Trend oscillators | 13 | 0 | 0% / 0% / 8% | -22 / -22 / -25 | 0 | 0% / 0% / 0% | -19 / -11 / -29 |
| 5m | Channels and breakouts | 14 | 0 | 64% / 0% / 0% | -19 / -21 / -25 | 0 | 0% / 0% / 0% | -19 / -12 / -30 |
| 5m | Volume and order flow | 10 | 0 | 10% / 0% / 10% | -22 / -22 / -25 | 0 | 0% / 0% / 0% | -17 / -12 / -29 |
| 5m | Mean reversion | 11 | 2 | 73% / 55% / 27% | -19 / -17 / -25 | 1 | 73% / 45% / 9% | -10 / -7 / -30 |
| 5m | Controls (no skill by construction) | 14 | 0 | 21% / 7% / 14% | -22 / -21 / -26 | 0 | 7% / 7% / 0% | -16 / -9 / -29 |
| 15m | Moving-average rules | 30 | 0 | 0% / 13% / 0% | -20 / -16 / -26 | 0 | 13% / 0% / 10% | -4 / +15 / -38 |
| 15m | Trend oscillators | 13 | 0 | 0% / 0% / 8% | -20 / -17 / -28 | 0 | 0% / 0% / 8% | -6 / +15 / -39 |
| 15m | Channels and breakouts | 14 | 0 | 0% / 43% / 0% | -23 / -10 / -29 | 0 | 21% / 36% / 0% | -0 / +20 / -42 |
| 15m | Volume and order flow | 10 | 0 | 0% / 0% / 0% | -20 / -17 / -27 | 0 | 0% / 0% / 0% | -4 / +15 / -39 |
| 15m | Mean reversion | 11 | 1 | 64% / 64% / 0% | -11 / -7 / -27 | 1 | 36% / 27% / 27% | +1 / +24 / -35 |
| 15m | Controls (no skill by construction) | 14 | 0 | 21% / 14% / 14% | -20 / -14 / -28 | 0 | 0% / 7% / 21% | -3 / +19 / -37 |
| 30m | Moving-average rules | 30 | 0 | 7% / 17% / 0% | -17 / -1 / -28 | 1 | 10% / 7% / 13% | +21 / +79 / -41 |
| 30m | Trend oscillators | 13 | 0 | 0% / 8% / 0% | -18 / -4 / -31 | 0 | 0% / 8% / 0% | +19 / +72 / -45 |
| 30m | Channels and breakouts | 14 | 0 | 0% / 64% / 0% | -15 / +12 / -37 | 0 | 21% / 7% / 0% | +24 / +99 / -47 |
| 30m | Volume and order flow | 10 | 0 | 0% / 20% / 0% | -19 / -7 / -28 | 0 | 0% / 10% / 0% | +20 / +68 / -50 |
| 30m | Mean reversion | 11 | 1 | 18% / 55% / 18% | -9 / +8 / -35 | 0 | 0% / 18% / 0% | +25 / +55 / -53 |
| 30m | Controls (no skill by construction) | 14 | 0 | 14% / 14% / 0% | -18 / +1 / -34 | 0 | 7% / 36% / 14% | +25 / +68 / -59 |
| 1h | Moving-average rules | 30 | 0 | 20% / 23% / 10% | +7 / +18 / -32 | 0 | 23% / 3% / 10% | +97 / +139 / -63 |
| 1h | Trend oscillators | 13 | 0 | 15% / 8% / 0% | +1 / +21 / -39 | 0 | 23% / 8% / 0% | +75 / +152 / -76 |
| 1h | Channels and breakouts | 14 | 0 | 43% / 57% / 0% | +16 / +45 / -46 | 0 | 50% / 14% / 0% | +112 / +179 / -72 |
| 1h | Volume and order flow | 10 | 0 | 10% / 10% / 0% | -1 / +14 / -40 | 1 | 10% / 20% / 10% | +72 / +158 / -75 |
| 1h | Mean reversion | 11 | 0 | 27% / 0% / 9% | -32 / -22 / -50 | 0 | 9% / 9% / 9% | +57 / +83 / -66 |
| 1h | Controls (no skill by construction) | 14 | 0 | 7% / 7% / 0% | -2 / +15 / -38 | 0 | 21% / 0% / 7% | +94 / +152 / -66 |
| 2h | Moving-average rules | 30 | 0 | 23% / 27% / 0% | +46 / +116 / -35 | 0 | 10% / 3% / 3% | +242 / +287 / -77 |
| 2h | Trend oscillators | 13 | 0 | 8% / 8% / 0% | +22 / +82 / -52 | 0 | 23% / 0% / 8% | +223 / +307 / -119 |
| 2h | Channels and breakouts | 14 | 1 | 64% / 43% / 7% | +75 / +152 / -51 | 0 | 36% / 21% / 0% | +262 / +360 / -118 |
| 2h | Volume and order flow | 10 | 0 | 10% / 10% / 10% | +15 / +69 / -54 | 0 | 10% / 10% / 0% | +210 / +316 / -122 |
| 2h | Mean reversion | 11 | 0 | 0% / 9% / 27% | +1 / +54 / -39 | 0 | 9% / 0% / 18% | +176 / +310 / -78 |
| 2h | Controls (no skill by construction) | 14 | 0 | 7% / 7% / 0% | +23 / +32 / -60 | 0 | 0% / 0% / 0% | +153 / +303 / -129 |
| 4h | Moving-average rules | 30 | 0 | 20% / 3% / 10% | +127 / +141 / -67 | 0 | 10% / 3% / 0% | +402 / +576 / -197 |
| 4h | Trend oscillators | 13 | 0 | 46% / 0% / 31% | +118 / +163 / -62 | 0 | 31% / 0% / 8% | +465 / +603 / -264 |
| 4h | Channels and breakouts | 14 | 1 | 57% / 36% / 7% | +170 / +263 / -59 | 0 | 21% / 43% / 0% | +466 / +946 / -295 |
| 4h | Volume and order flow | 10 | 1 | 20% / 0% / 30% | +105 / +124 / -55 | 0 | 40% / 0% / 10% | +453 / +592 / -212 |
| 4h | Mean reversion | 11 | 0 | 0% / 27% / 0% | +34 / +203 / -116 | 0 | 0% / 9% / 0% | +264 / +646 / -216 |
| 4h | Controls (no skill by construction) | 14 | 0 | 21% / 7% / 14% | +68 / +120 / -77 | 0 | 0% / 7% / 7% | +453 / +733 / -284 |

## Which entries carry

An entry carries when at least 4 of its seven menu items pass the three-year rule (robust and skill, with enough trades): the median of the menu, never its best item. The fourteen controls per timeframe go through the same rule.

| Timeframe | Entries that carry | Controls that carry | Entries with at least one passing item | Controls with at least one | Entries whose own exit passes | Controls whose own exit passes |
|---|---|---|---|---|---|---|
| 5m | 0 of 78 | 0 of 14 | 0 | 0 | 0 | 0 |
| 15m | 0 of 78 | 0 of 14 | 2 | 0 | 0 | 0 |
| 30m | 1 of 78 | 0 of 14 | 3 | 0 | 2 | 0 |
| 1h | 0 of 78 | 0 of 14 | 1 | 0 | 5 | 0 |
| 2h | 0 of 78 | 0 of 14 | 1 | 0 | 3 | 0 |
| 4h | 0 of 78 | 0 of 14 | 2 | 0 | 3 | 0 |

The entries that carry, with the median of their seven items and their own exit beside it:

| Timeframe | Entry | Family | Items passing | Which | Median item: wealth 20 / 21 / 22 | Median item: per trade, bp | Own exit: wealth | Own exit passes | Coins up over three years (median passing item) |
|---|---|---|---|---|---|---|---|---|---|
| 30m | `rsi2_pullback(200,2,10,5)` | Mean reversion | 4 of 7 | time12, trail3, tp3_sl1.5, tp1.5_sl3 | 1.87 / 2.64 / 0.73 | +45 / +73 / -16 | 0.93 / 1.44 / 0.61 | no | 5 of 8 |

## Which exit helps which kind of entry

Each item is paired with the rule's own exit on the same entry. *Change* is the median over a family's entries of the change in book wealth (log, so +0.10 is about 10% more wealth that year). An exit *helps* a family at a timeframe when, in each of the three years, that median is above zero, at least 60% of the entries improve, and the result before costs improves too. The control rows are what the exit does to random entries.

**5m**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | +0.67 / -0.07 / +0.84 | 63% / 40% / 100% | -0.10 / -0.72 / +0.40 | 0.93 | no |
| Moving-average rules | Out after 48 bars | 30 | +2.45 / +2.11 / +1.79 | 83% / 77% / 100% | +0.19 / +0.22 / +0.09 | 0.58 | **helps** |
| Moving-average rules | Trailing stop, 3 ATR | 30 | +1.12 / +0.62 / +1.03 | 63% / 60% / 100% | -0.37 / -0.72 / +0.04 | 0.75 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +2.62 / +1.98 / +2.18 | 87% / 77% / 100% | -0.05 / -0.32 / +0.13 | 0.52 | no |
| Moving-average rules | Trailing stop, 5% | 30 | +3.44 / +2.21 / +2.68 | 87% / 80% / 100% | +0.22 / -0.38 / -0.09 | 0.40 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | +0.87 / +0.13 / +1.07 | 67% / 53% / 100% | -0.16 / -0.94 / +0.32 | 0.87 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | +0.61 / -0.08 / +1.07 | 67% / 47% / 100% | -0.27 / -1.03 / +0.42 | 0.87 | no |
| Trend oscillators | Out after 12 bars | 13 | +5.37 / +4.41 / +4.11 | 100% / 85% / 100% | +0.73 / -0.13 / +0.43 | 0.64 | no |
| Trend oscillators | Out after 48 bars | 13 | +9.00 / +8.91 / +7.50 | 100% / 100% / 100% | +0.77 / +1.03 / -0.06 | 0.30 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +7.97 / +7.61 / +7.20 | 100% / 100% / 100% | -0.07 / -0.27 / -0.17 | 0.37 | no |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +9.49 / +9.19 / +8.37 | 100% / 100% / 100% | +0.20 / +0.16 / -0.10 | 0.23 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +10.42 / +9.61 / +8.77 | 100% / 100% / 100% | +0.52 / +0.12 / -0.20 | 0.19 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | +6.11 / +5.22 / +5.80 | 100% / 92% / 100% | +0.15 / -0.62 / +0.26 | 0.51 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | +5.39 / +4.81 / +5.03 | 100% / 85% / 100% | +0.06 / -0.74 / +0.29 | 0.55 | no |
| Channels and breakouts | Out after 12 bars | 14 | +1.13 / +0.11 / +0.66 | 100% / 64% / 100% | +0.65 / -0.21 / +0.44 | 0.96 | no |
| Channels and breakouts | Out after 48 bars | 14 | +1.89 / +1.77 / +1.17 | 100% / 100% / 100% | +0.78 / +0.66 / +0.08 | 0.68 | **helps** |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.98 / +0.73 / +0.79 | 100% / 93% / 100% | +0.02 / -0.16 / +0.04 | 0.77 | no |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +2.14 / +1.57 / +1.64 | 100% / 100% / 100% | +0.55 / +0.25 / +0.20 | 0.58 | **helps** |
| Channels and breakouts | Trailing stop, 5% | 14 | +2.40 / +1.77 / +1.74 | 100% / 100% / 100% | +0.67 / +0.20 / -0.04 | 0.49 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | +0.88 / +0.21 / +0.70 | 100% / 71% / 100% | +0.25 / -0.26 / +0.23 | 0.89 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | +0.77 / +0.15 / +0.92 | 100% / 86% / 100% | +0.33 / -0.20 / +0.39 | 0.90 | no |
| Volume and order flow | Out after 12 bars | 10 | +5.88 / +4.52 / +5.11 | 100% / 100% / 100% | +0.98 / -0.15 / +0.49 | 0.62 | no |
| Volume and order flow | Out after 48 bars | 10 | +10.64 / +9.90 / +8.82 | 100% / 100% / 100% | +1.23 / +1.34 / +0.17 | 0.29 | **helps** |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +8.22 / +7.18 / +7.78 | 100% / 100% / 100% | +0.21 / -0.34 / -0.14 | 0.37 | no |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +10.74 / +9.46 / +9.53 | 100% / 100% / 100% | +0.64 / +0.16 / +0.07 | 0.24 | **helps** |
| Volume and order flow | Trailing stop, 5% | 10 | +11.74 / +10.13 / +10.12 | 100% / 100% / 100% | +0.95 / +0.28 / +0.06 | 0.19 | **helps** |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | +6.52 / +5.32 / +6.19 | 100% / 100% / 100% | +0.26 / -0.61 / +0.31 | 0.51 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | +6.21 / +5.03 / +6.11 | 100% / 100% / 100% | +0.33 / -0.54 / +0.38 | 0.54 | no |
| Mean reversion | Out after 12 bars | 11 | -0.31 / -0.77 / +0.37 | 36% / 36% / 82% | -0.41 / -0.95 / -0.14 | 0.96 | no |
| Mean reversion | Out after 48 bars | 11 | +1.88 / +2.20 / +1.41 | 100% / 91% / 73% | +0.06 / -0.01 / -0.51 | 0.53 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.48 / +0.41 / +1.08 | 64% / 64% / 73% | -0.67 / -1.30 / -0.39 | 0.65 | no |
| Mean reversion | Trailing stop, 5 ATR | 11 | +2.06 / +1.50 / +1.73 | 100% / 82% / 100% | -0.21 / -0.60 / -0.22 | 0.47 | no |
| Mean reversion | Trailing stop, 5% | 11 | +2.38 / +1.52 / +1.94 | 100% / 73% / 100% | -0.02 / -0.99 / -0.47 | 0.41 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.19 / -0.79 / +0.80 | 55% / 45% / 82% | -1.02 / -1.59 / -0.22 | 0.79 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | -0.43 / -0.97 / +0.36 | 36% / 36% / 73% | -0.64 / -1.36 / -0.23 | 0.91 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.34 / -0.39 / +0.80 | 36% / 36% / 100% | -0.78 / -0.99 / +0.22 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | +2.11 / +2.27 / +1.84 | 64% / 64% / 100% | -0.11 / +0.06 / -0.09 | 0.57 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | +0.72 / +0.55 / +1.41 | 64% / 64% / 100% | -0.97 / -1.31 / -0.15 | 0.66 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +2.15 / +2.19 / +2.33 | 64% / 64% / 100% | -0.58 / -0.56 / -0.06 | 0.48 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | +2.78 / +2.21 / +2.55 | 64% / 64% / 100% | -0.43 / -0.83 / -0.21 | 0.39 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.24 / -0.70 / +0.90 | 36% / 29% / 100% | -1.17 / -1.69 / -0.03 | 0.83 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.16 / -0.84 / +0.90 | 43% / 29% / 100% | -0.75 / -1.51 / +0.29 | 0.88 | no |

**15m**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | -0.23 / -0.73 / +0.37 | 43% / 23% / 100% | -0.63 / -1.50 / +0.22 | 0.93 | no |
| Moving-average rules | Out after 48 bars | 30 | +0.38 / +0.36 / +0.55 | 57% / 57% / 80% | -0.37 / -0.65 / -0.07 | 0.59 | no |
| Moving-average rules | Trailing stop, 3 ATR | 30 | +0.31 / -0.44 / +0.64 | 57% / 43% / 100% | -0.39 / -0.90 / +0.14 | 0.73 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +0.92 / +0.14 / +0.72 | 83% / 60% / 100% | -0.04 / -0.57 / +0.11 | 0.51 | no |
| Moving-average rules | Trailing stop, 5% | 30 | +0.83 / -0.42 / +0.87 | 77% / 43% / 100% | -0.14 / -1.34 / +0.05 | 0.47 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | -0.09 / -1.00 / +0.72 | 50% / 20% / 100% | -0.66 / -1.53 / +0.35 | 0.86 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | -0.00 / -0.97 / +0.65 | 50% / 23% / 100% | -0.63 / -1.74 / +0.31 | 0.87 | no |
| Trend oscillators | Out after 12 bars | 13 | +1.91 / +1.59 / +1.22 | 77% / 69% / 100% | +0.22 / +0.01 / +0.11 | 0.64 | **helps** |
| Trend oscillators | Out after 48 bars | 13 | +3.78 / +3.78 / +2.18 | 100% / 92% / 100% | +0.91 / +1.25 / -0.15 | 0.31 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +3.25 / +2.54 / +2.17 | 100% / 92% / 100% | +0.45 / +0.04 / -0.05 | 0.34 | no |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +3.89 / +3.44 / +2.30 | 100% / 100% / 100% | +0.66 / +0.69 / -0.24 | 0.23 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +4.23 / +2.72 / +2.49 | 100% / 92% / 100% | +0.75 / -0.21 / -0.08 | 0.22 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | +2.56 / +1.13 / +1.89 | 77% / 69% / 100% | +0.33 / -0.68 / +0.30 | 0.49 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | +2.32 / +0.99 / +1.50 | 69% / 69% / 100% | +0.33 / -0.75 / +0.18 | 0.55 | no |
| Channels and breakouts | Out after 12 bars | 14 | +0.22 / +0.17 / +0.32 | 86% / 71% / 86% | +0.11 / +0.12 / +0.12 | 0.97 | **helps** |
| Channels and breakouts | Out after 48 bars | 14 | +1.00 / +1.34 / +0.15 | 100% / 100% / 64% | +0.63 / +1.04 / -0.22 | 0.69 | no |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.67 / +0.69 / +0.40 | 86% / 86% / 93% | +0.31 / +0.32 / +0.10 | 0.73 | **helps** |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +1.32 / +1.52 / +0.59 | 100% / 86% / 100% | +0.64 / +0.82 / +0.03 | 0.56 | **helps** |
| Channels and breakouts | Trailing stop, 5% | 14 | +1.30 / +0.62 / +0.63 | 100% / 86% / 100% | +0.59 / +0.11 / -0.01 | 0.54 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | +0.24 / +0.08 / +0.54 | 86% / 64% / 100% | +0.00 / -0.21 / +0.23 | 0.89 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | +0.34 / -0.10 / +0.44 | 86% / 43% / 93% | +0.18 / -0.35 / +0.25 | 0.91 | no |
| Volume and order flow | Out after 12 bars | 10 | +2.23 / +1.98 / +2.06 | 100% / 90% / 100% | +0.33 / -0.02 / +0.38 | 0.60 | no |
| Volume and order flow | Out after 48 bars | 10 | +4.28 / +4.32 / +3.06 | 100% / 100% / 100% | +0.86 / +1.38 / -0.00 | 0.28 | no |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +3.74 / +2.93 / +2.85 | 100% / 100% / 100% | +0.44 / -0.03 / +0.07 | 0.34 | no |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +4.45 / +3.84 / +3.22 | 100% / 100% / 100% | +0.63 / +0.55 / -0.07 | 0.22 | no |
| Volume and order flow | Trailing stop, 5% | 10 | +4.60 / +3.03 / +3.44 | 100% / 100% / 100% | +0.63 / -0.24 / -0.06 | 0.21 | no |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | +2.76 / +1.31 / +2.66 | 100% / 90% / 100% | +0.07 / -0.95 / +0.45 | 0.48 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | +2.75 / +1.66 / +2.52 | 100% / 90% / 100% | +0.33 / -0.68 / +0.42 | 0.52 | no |
| Mean reversion | Out after 12 bars | 11 | +0.15 / -0.43 / +0.10 | 82% / 36% / 64% | -0.06 / -0.68 / -0.17 | 0.96 | no |
| Mean reversion | Out after 48 bars | 11 | +1.01 / +0.63 / +0.40 | 82% / 73% / 64% | +0.13 / +0.09 / -0.21 | 0.56 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.34 / +0.02 / +0.39 | 82% / 55% / 64% | -0.19 / -0.55 / -0.33 | 0.62 | no |
| Mean reversion | Trailing stop, 5 ATR | 11 | +1.01 / +1.00 / +0.38 | 100% / 82% / 55% | +0.10 / -0.12 / -0.46 | 0.47 | no |
| Mean reversion | Trailing stop, 5% | 11 | +1.19 / +0.12 / +0.21 | 100% / 55% / 64% | +0.08 / -0.84 / -0.58 | 0.45 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.02 / -0.57 / +0.38 | 55% / 27% / 64% | -0.30 / -1.10 / -0.18 | 0.79 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | +0.06 / -0.51 / +0.14 | 55% / 36% / 55% | -0.30 / -0.73 / -0.27 | 0.92 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.23 / -0.67 / +0.66 | 36% / 29% / 86% | -0.49 / -0.97 / +0.10 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | +0.89 / +0.56 / +0.79 | 64% / 64% / 93% | +0.14 / -0.14 / -0.14 | 0.57 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | +0.22 / -0.29 / +0.85 | 57% / 43% / 100% | -0.61 / -0.81 / -0.06 | 0.64 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +0.90 / +0.45 / +0.81 | 71% / 71% / 100% | -0.11 / -0.26 / +0.02 | 0.46 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | +1.03 / +0.07 / +0.80 | 71% / 50% / 100% | -0.20 / -0.82 / -0.05 | 0.44 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.34 / -0.84 / +0.62 | 43% / 29% / 100% | -0.78 / -1.49 / +0.20 | 0.81 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.13 / -0.69 / +0.68 | 43% / 29% / 100% | -0.50 / -1.05 / +0.26 | 0.88 | no |

**30m**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | -0.94 / -1.32 / +0.34 | 23% / 7% / 97% | -1.11 / -1.66 / +0.17 | 0.94 | no |
| Moving-average rules | Out after 48 bars | 30 | -0.22 / -0.46 / +0.29 | 43% / 37% / 97% | -0.48 / -0.81 / +0.07 | 0.61 | no |
| Moving-average rules | Trailing stop, 3 ATR | 30 | +0.09 / -0.55 / +0.50 | 50% / 30% / 100% | -0.15 / -0.81 / +0.17 | 0.72 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +0.48 / +0.10 / +0.40 | 63% / 50% / 90% | +0.05 / -0.30 / +0.03 | 0.51 | no |
| Moving-average rules | Trailing stop, 5% | 30 | +0.38 / -1.04 / +0.37 | 60% / 20% / 87% | -0.09 / -1.41 / -0.08 | 0.54 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | -0.73 / -1.22 / +0.49 | 33% / 10% / 100% | -0.94 / -1.65 / +0.23 | 0.86 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | -0.53 / -1.35 / +0.49 | 30% / 7% / 100% | -0.82 / -1.73 / +0.26 | 0.87 | no |
| Trend oscillators | Out after 12 bars | 13 | +0.45 / +0.07 / +0.72 | 62% / 62% / 100% | -0.12 / -0.36 / +0.09 | 0.64 | no |
| Trend oscillators | Out after 48 bars | 13 | +2.17 / +2.34 / +0.84 | 85% / 85% / 100% | +0.77 / +0.80 / -0.03 | 0.30 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +1.70 / +1.61 / +1.26 | 100% / 77% / 100% | +0.54 / +0.19 / +0.10 | 0.33 | **helps** |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +2.23 / +2.65 / +1.21 | 100% / 92% / 100% | +0.75 / +0.92 / -0.00 | 0.22 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +2.06 / +1.17 / +1.11 | 100% / 62% / 100% | +0.53 / -0.43 / -0.10 | 0.25 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | +0.93 / +0.49 / +1.18 | 69% / 62% / 100% | +0.05 / -0.80 / +0.34 | 0.49 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | +0.57 / +0.23 / +1.02 | 69% / 62% / 100% | -0.05 / -0.48 / +0.28 | 0.55 | no |
| Channels and breakouts | Out after 12 bars | 14 | -0.20 / -0.15 / +0.11 | 29% / 36% / 79% | -0.30 / -0.21 / +0.04 | 0.97 | no |
| Channels and breakouts | Out after 48 bars | 14 | +0.66 / +0.77 / +0.21 | 86% / 93% / 86% | +0.49 / +0.63 / -0.03 | 0.69 | no |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.63 / +0.27 / +0.37 | 93% / 79% / 100% | +0.41 / +0.09 / +0.16 | 0.72 | **helps** |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +1.08 / +1.25 / +0.22 | 100% / 100% / 79% | +0.77 / +1.04 / -0.02 | 0.56 | no |
| Channels and breakouts | Trailing stop, 5% | 14 | +0.98 / +0.05 / +0.16 | 100% / 50% / 79% | +0.59 / -0.29 / -0.06 | 0.59 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | -0.28 / -0.30 / +0.39 | 36% / 21% / 100% | -0.41 / -0.41 / +0.30 | 0.88 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | -0.00 / -0.46 / +0.28 | 50% / 21% / 93% | -0.16 / -0.61 / +0.18 | 0.91 | no |
| Volume and order flow | Out after 12 bars | 10 | +0.69 / +0.60 / +1.17 | 90% / 70% / 100% | -0.16 / -0.40 / +0.27 | 0.61 | no |
| Volume and order flow | Out after 48 bars | 10 | +2.57 / +2.67 / +1.39 | 100% / 100% / 100% | +0.87 / +1.11 / -0.08 | 0.27 | no |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +2.29 / +1.87 / +1.53 | 100% / 90% / 100% | +0.65 / +0.30 / +0.03 | 0.32 | **helps** |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +2.70 / +2.82 / +1.50 | 100% / 100% / 100% | +0.91 / +1.06 / -0.12 | 0.21 | no |
| Volume and order flow | Trailing stop, 5% | 10 | +2.48 / +1.32 / +1.54 | 100% / 90% / 100% | +0.60 / -0.33 / -0.15 | 0.24 | no |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | +1.52 / +0.71 / +1.54 | 90% / 70% / 100% | +0.08 / -0.65 / +0.30 | 0.48 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | +1.21 / +0.46 / +1.45 | 90% / 70% / 100% | +0.09 / -0.82 / +0.36 | 0.50 | no |
| Mean reversion | Out after 12 bars | 11 | +0.10 / +0.03 / +0.09 | 91% / 64% / 73% | -0.03 / -0.07 / -0.06 | 0.96 | no |
| Mean reversion | Out after 48 bars | 11 | +0.61 / +0.60 / -0.09 | 100% / 91% / 45% | +0.33 / +0.26 / -0.29 | 0.57 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.56 / +0.17 / +0.15 | 100% / 73% / 73% | +0.21 / +0.11 / -0.18 | 0.62 | no |
| Mean reversion | Trailing stop, 5 ATR | 11 | +0.87 / +0.93 / +0.12 | 100% / 100% / 55% | +0.46 / +0.34 / -0.31 | 0.46 | no |
| Mean reversion | Trailing stop, 5% | 11 | +0.49 / +0.37 / +0.10 | 100% / 64% / 64% | +0.19 / -0.17 / -0.34 | 0.49 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.21 / +0.04 / +0.26 | 82% / 55% / 82% | -0.04 / -0.44 / -0.03 | 0.80 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | +0.05 / -0.31 / +0.23 | 64% / 27% / 100% | -0.09 / -0.52 / +0.04 | 0.91 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.57 / -0.62 / +0.49 | 43% / 29% / 93% | -0.79 / -0.87 / +0.16 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | +0.45 / +0.41 / +0.31 | 64% / 57% / 86% | +0.05 / +0.06 / -0.29 | 0.57 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | +0.41 / +0.04 / +0.66 | 64% / 50% / 100% | -0.16 / -0.37 / +0.18 | 0.62 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +0.69 / +0.96 / +0.62 | 71% / 64% / 93% | -0.02 / +0.37 / -0.00 | 0.46 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | +0.50 / -0.28 / +0.66 | 71% / 36% / 93% | -0.08 / -0.77 / -0.04 | 0.49 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.40 / -0.78 / +0.60 | 36% / 36% / 100% | -0.71 / -1.09 / +0.21 | 0.81 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.25 / -1.02 / +0.66 | 43% / 29% / 100% | -0.49 / -1.29 / +0.21 | 0.87 | no |

**1h**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | -0.91 / -1.29 / +0.26 | 7% / 7% / 90% | -1.08 / -1.56 / +0.12 | 0.94 | no |
| Moving-average rules | Out after 48 bars | 30 | -0.31 / -0.62 / +0.14 | 33% / 23% / 77% | -0.45 / -0.72 / -0.02 | 0.62 | no |
| Moving-average rules | Trailing stop, 3 ATR | 30 | -0.08 / -0.56 / +0.14 | 43% / 20% / 83% | -0.22 / -0.76 / -0.02 | 0.73 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +0.16 / -0.38 / +0.25 | 57% / 20% / 87% | -0.05 / -0.48 / +0.06 | 0.52 | no |
| Moving-average rules | Trailing stop, 5% | 30 | -0.21 / -0.99 / +0.17 | 33% / 7% / 87% | -0.37 / -1.22 / -0.01 | 0.64 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | -0.85 / -1.25 / +0.32 | 7% / 3% / 93% | -1.02 / -1.42 / +0.18 | 0.86 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | -0.94 / -1.44 / +0.41 | 3% / 3% / 100% | -1.10 / -1.75 / +0.25 | 0.89 | no |
| Trend oscillators | Out after 12 bars | 13 | +0.14 / -0.25 / +0.31 | 54% / 38% / 92% | -0.32 / -0.47 / -0.04 | 0.64 | no |
| Trend oscillators | Out after 48 bars | 13 | +1.26 / +0.81 / +0.18 | 77% / 85% / 69% | +0.34 / +0.46 / -0.30 | 0.31 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +1.39 / +0.74 / +0.41 | 92% / 69% / 77% | +0.51 / +0.32 / -0.13 | 0.33 | no |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +1.58 / +0.78 / +0.39 | 100% / 85% / 85% | +0.66 / +0.33 / -0.21 | 0.22 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +1.12 / +0.12 / +0.46 | 92% / 54% / 85% | +0.18 / -0.54 / -0.17 | 0.31 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | +0.11 / -0.53 / +0.47 | 54% / 38% / 85% | -0.50 / -0.89 / +0.01 | 0.48 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | +0.38 / -0.61 / +0.54 | 62% / 31% / 100% | -0.45 / -0.96 / +0.06 | 0.56 | no |
| Channels and breakouts | Out after 12 bars | 14 | -0.17 / -0.35 / +0.02 | 29% / 21% / 50% | -0.26 / -0.45 / -0.06 | 0.98 | no |
| Channels and breakouts | Out after 48 bars | 14 | +0.50 / +0.38 / -0.17 | 79% / 79% / 43% | +0.32 / +0.33 / -0.27 | 0.70 | no |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.51 / +0.27 / -0.06 | 86% / 79% / 43% | +0.39 / +0.16 / -0.16 | 0.72 | no |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +0.75 / +0.63 / +0.04 | 100% / 93% / 50% | +0.57 / +0.45 / -0.12 | 0.57 | no |
| Channels and breakouts | Trailing stop, 5% | 14 | +0.47 / -0.28 / +0.05 | 86% / 21% / 57% | +0.31 / -0.44 / -0.09 | 0.67 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | -0.25 / -0.54 / +0.10 | 29% / 14% / 64% | -0.36 / -0.69 / +0.01 | 0.88 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | -0.39 / -0.63 / +0.22 | 21% / 14% / 93% | -0.48 / -0.80 / +0.08 | 0.91 | no |
| Volume and order flow | Out after 12 bars | 10 | -0.03 / -0.45 / +0.34 | 50% / 30% / 80% | -0.59 / -0.76 / -0.09 | 0.61 | no |
| Volume and order flow | Out after 48 bars | 10 | +0.67 / +0.97 / +0.39 | 100% / 100% / 100% | +0.06 / +0.41 / -0.28 | 0.27 | no |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +1.02 / +0.81 / +0.30 | 100% / 100% / 90% | +0.41 / +0.22 / -0.22 | 0.32 | no |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +1.10 / +1.06 / +0.45 | 100% / 100% / 100% | +0.43 / +0.41 / -0.29 | 0.21 | no |
| Volume and order flow | Trailing stop, 5% | 10 | +0.88 / +0.26 / +0.41 | 100% / 70% / 90% | +0.17 / -0.38 / -0.28 | 0.31 | no |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | +0.01 / -0.49 / +0.50 | 50% / 30% / 100% | -0.57 / -1.09 / -0.04 | 0.47 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | -0.05 / -0.58 / +0.43 | 40% / 20% / 90% | -0.62 / -1.07 / -0.06 | 0.51 | no |
| Mean reversion | Out after 12 bars | 11 | -0.02 / -0.31 / +0.01 | 45% / 27% / 55% | -0.11 / -0.42 / -0.08 | 0.96 | no |
| Mean reversion | Out after 48 bars | 11 | +0.53 / +0.68 / -0.01 | 91% / 73% / 45% | +0.30 / +0.61 / -0.06 | 0.58 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.81 / +0.49 / -0.16 | 100% / 73% / 18% | +0.64 / +0.27 / -0.31 | 0.63 | no |
| Mean reversion | Trailing stop, 5 ATR | 11 | +1.25 / +0.98 / -0.08 | 100% / 82% / 27% | +0.86 / +0.58 / -0.19 | 0.47 | no |
| Mean reversion | Trailing stop, 5% | 11 | +0.70 / +0.23 / -0.11 | 100% / 64% / 27% | +0.51 / -0.04 / -0.25 | 0.59 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.41 / -0.04 / -0.02 | 91% / 45% / 45% | +0.02 / -0.26 / -0.14 | 0.80 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | +0.29 / -0.27 / +0.11 | 91% / 36% / 73% | +0.12 / -0.32 / -0.01 | 0.91 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.42 / -1.18 / +0.42 | 36% / 29% / 100% | -0.59 / -1.38 / +0.23 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | +0.43 / +0.15 / +0.53 | 57% / 50% / 100% | +0.13 / +0.06 / -0.07 | 0.57 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | +0.42 / -0.47 / +0.40 | 64% / 36% / 86% | +0.05 / -0.73 / +0.07 | 0.62 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +0.65 / +0.03 / +0.45 | 71% / 50% / 86% | +0.27 / -0.21 / -0.06 | 0.46 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | +0.38 / -0.83 / +0.50 | 64% / 29% / 93% | +0.04 / -1.10 / +0.02 | 0.58 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.23 / -0.96 / +0.54 | 36% / 21% / 93% | -0.42 / -1.23 / +0.26 | 0.80 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.36 / -1.35 / +0.59 | 36% / 21% / 100% | -0.62 / -1.60 / +0.21 | 0.88 | no |

**2h**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | -0.81 / -1.43 / +0.25 | 3% / 0% / 97% | -1.00 / -1.61 / +0.17 | 0.94 | no |
| Moving-average rules | Out after 48 bars | 30 | -0.29 / -0.94 / +0.08 | 27% / 27% / 70% | -0.42 / -1.08 / -0.01 | 0.62 | no |
| Moving-average rules | Trailing stop, 3 ATR | 30 | -0.15 / -0.80 / +0.07 | 33% / 23% / 57% | -0.30 / -0.89 / -0.06 | 0.73 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +0.12 / -0.80 / -0.02 | 63% / 17% / 40% | -0.02 / -0.86 / -0.11 | 0.53 | no |
| Moving-average rules | Trailing stop, 5% | 30 | -0.24 / -1.43 / +0.06 | 30% / 3% / 63% | -0.36 / -1.61 / -0.04 | 0.76 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | -0.81 / -1.54 / +0.21 | 3% / 0% / 93% | -0.97 / -1.77 / +0.09 | 0.87 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | -0.91 / -1.66 / +0.27 | 3% / 0% / 97% | -1.04 / -1.88 / +0.16 | 0.89 | no |
| Trend oscillators | Out after 12 bars | 13 | -0.15 / -0.46 / +0.15 | 38% / 31% / 85% | -0.40 / -0.53 / +0.06 | 0.66 | no |
| Trend oscillators | Out after 48 bars | 13 | +0.67 / +0.60 / +0.08 | 85% / 85% / 54% | +0.31 / +0.48 / -0.18 | 0.31 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +0.69 / +0.26 / +0.08 | 77% / 69% / 54% | +0.34 / +0.13 / -0.13 | 0.34 | no |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +0.84 / +0.31 / -0.05 | 92% / 77% / 46% | +0.34 / +0.17 / -0.28 | 0.23 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +0.57 / -0.22 / +0.12 | 77% / 31% / 69% | +0.26 / -0.56 / -0.11 | 0.42 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | +0.01 / -0.64 / +0.19 | 54% / 0% / 92% | -0.50 / -0.81 / +0.02 | 0.49 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | -0.37 / -0.79 / +0.33 | 15% / 0% / 100% | -0.73 / -0.91 / +0.19 | 0.56 | no |
| Channels and breakouts | Out after 12 bars | 14 | -0.18 / -0.47 / +0.14 | 29% / 14% / 86% | -0.25 / -0.52 / +0.10 | 0.97 | no |
| Channels and breakouts | Out after 48 bars | 14 | +0.26 / +0.40 / -0.07 | 86% / 71% / 29% | +0.24 / +0.40 / -0.12 | 0.70 | no |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.34 / +0.10 / -0.03 | 86% / 64% / 43% | +0.30 / +0.05 / -0.04 | 0.72 | no |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +0.64 / +0.18 / -0.13 | 100% / 64% / 29% | +0.50 / +0.27 / -0.15 | 0.58 | no |
| Channels and breakouts | Trailing stop, 5% | 14 | +0.23 / -0.58 / +0.01 | 86% / 14% / 57% | +0.18 / -0.64 / -0.05 | 0.76 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | -0.28 / -0.73 / +0.14 | 29% / 14% / 93% | -0.34 / -0.79 / +0.05 | 0.89 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | -0.37 / -0.82 / +0.17 | 14% / 7% / 100% | -0.58 / -0.99 / +0.13 | 0.92 | no |
| Volume and order flow | Out after 12 bars | 10 | -0.20 / -0.60 / +0.25 | 10% / 10% / 90% | -0.47 / -0.85 / +0.03 | 0.63 | no |
| Volume and order flow | Out after 48 bars | 10 | +0.49 / +0.57 / +0.07 | 100% / 80% / 70% | +0.20 / +0.36 / -0.21 | 0.28 | no |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +0.66 / +0.10 / +0.14 | 100% / 60% / 70% | +0.31 / -0.17 / -0.15 | 0.33 | no |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +0.66 / +0.40 / +0.02 | 100% / 80% / 60% | +0.32 / +0.10 / -0.21 | 0.22 | no |
| Volume and order flow | Trailing stop, 5% | 10 | +0.47 / -0.37 / +0.13 | 100% / 20% / 90% | +0.12 / -0.71 / -0.12 | 0.41 | no |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | -0.16 / -0.68 / +0.17 | 0% / 10% / 80% | -0.47 / -1.01 / -0.10 | 0.49 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | -0.38 / -0.77 / +0.31 | 0% / 10% / 100% | -0.72 / -1.10 / +0.11 | 0.52 | no |
| Mean reversion | Out after 12 bars | 11 | +0.17 / -0.24 / +0.22 | 82% / 27% / 73% | +0.05 / -0.30 / +0.15 | 0.96 | no |
| Mean reversion | Out after 48 bars | 11 | +0.70 / +0.32 / +0.04 | 100% / 82% / 55% | +0.50 / +0.37 / -0.07 | 0.58 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.62 / +0.30 / +0.04 | 100% / 73% / 64% | +0.38 / +0.27 / -0.07 | 0.63 | no |
| Mean reversion | Trailing stop, 5 ATR | 11 | +0.86 / +0.37 / +0.04 | 100% / 64% / 64% | +0.70 / +0.49 / -0.09 | 0.48 | no |
| Mean reversion | Trailing stop, 5% | 11 | +0.55 / -0.21 / +0.04 | 100% / 27% / 64% | +0.33 / -0.31 / -0.05 | 0.74 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.16 / -0.37 / +0.20 | 73% / 27% / 82% | +0.05 / -0.50 / +0.12 | 0.80 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | +0.06 / -0.35 / +0.13 | 82% / 36% / 73% | +0.02 / -0.40 / +0.06 | 0.91 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.50 / -0.73 / +0.29 | 43% / 21% / 79% | -0.70 / -0.91 / +0.12 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | +0.05 / +0.31 / +0.17 | 57% / 57% / 71% | -0.07 / +0.25 / +0.02 | 0.57 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | +0.08 / -0.27 / +0.19 | 57% / 43% / 79% | -0.08 / -0.42 / -0.07 | 0.63 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +0.62 / +0.13 / +0.19 | 79% / 50% / 64% | +0.35 / +0.07 / -0.20 | 0.47 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | +0.14 / -0.65 / +0.24 | 57% / 21% / 86% | -0.05 / -0.89 / -0.03 | 0.70 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.42 / -0.79 / +0.29 | 36% / 21% / 79% | -0.63 / -1.02 / +0.12 | 0.81 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.50 / -0.99 / +0.43 | 36% / 14% / 86% | -0.74 / -1.22 / +0.18 | 0.88 | no |

**4h**

| Family | Exit | Entries | Change 20 / 21 / 22 | Share improving | Change before costs | Trips against own exit | Verdict |
|---|---|---|---|---|---|---|---|
| Moving-average rules | Out after 12 bars | 30 | -0.73 / -1.76 / +0.16 | 0% / 0% / 90% | -0.87 / -1.97 / +0.10 | 0.95 | no |
| Moving-average rules | Out after 48 bars | 30 | -0.60 / -1.04 / -0.25 | 20% / 13% / 33% | -0.67 / -1.15 / -0.30 | 0.63 | no |
| Moving-average rules | Trailing stop, 3 ATR | 30 | -0.17 / -0.74 / +0.10 | 20% / 23% / 73% | -0.21 / -0.83 / +0.05 | 0.74 | no |
| Moving-average rules | Trailing stop, 5 ATR | 30 | +0.06 / -0.68 / -0.04 | 70% / 27% / 47% | +0.01 / -0.76 / -0.07 | 0.53 | no |
| Moving-average rules | Trailing stop, 5% | 30 | -0.16 / -1.66 / +0.17 | 27% / 0% / 77% | -0.25 / -1.90 / +0.08 | 0.86 | no |
| Moving-average rules | Target 3 ATR, stop 1.5 ATR | 30 | -0.76 / -1.77 / +0.21 | 0% / 0% / 87% | -0.87 / -1.98 / +0.13 | 0.87 | no |
| Moving-average rules | Target 1.5 ATR, stop 3 ATR | 30 | -0.86 / -2.01 / +0.27 | 0% / 0% / 97% | -0.99 / -2.24 / +0.19 | 0.89 | no |
| Trend oscillators | Out after 12 bars | 13 | -0.38 / -0.75 / +0.12 | 23% / 23% / 85% | -0.49 / -0.80 / +0.06 | 0.66 | no |
| Trend oscillators | Out after 48 bars | 13 | +0.14 / +0.22 / -0.52 | 77% / 62% / 8% | -0.01 / +0.23 / -0.54 | 0.31 | no |
| Trend oscillators | Trailing stop, 3 ATR | 13 | +0.29 / +0.17 / -0.08 | 77% / 77% / 8% | +0.20 / +0.18 / -0.17 | 0.34 | no |
| Trend oscillators | Trailing stop, 5 ATR | 13 | +0.27 / +0.50 / -0.11 | 100% / 69% / 15% | +0.16 / +0.42 / -0.21 | 0.23 | no |
| Trend oscillators | Trailing stop, 5% | 13 | +0.17 / -0.74 / -0.05 | 77% / 0% / 38% | +0.09 / -0.89 / -0.14 | 0.54 | no |
| Trend oscillators | Target 3 ATR, stop 1.5 ATR | 13 | -0.27 / -0.99 / +0.11 | 15% / 0% / 85% | -0.51 / -1.17 / -0.01 | 0.50 | no |
| Trend oscillators | Target 1.5 ATR, stop 3 ATR | 13 | -0.73 / -1.00 / +0.20 | 0% / 0% / 85% | -0.90 / -1.19 / +0.10 | 0.58 | no |
| Channels and breakouts | Out after 12 bars | 14 | -0.20 / -0.56 / +0.03 | 21% / 21% / 79% | -0.24 / -0.65 / -0.01 | 0.98 | no |
| Channels and breakouts | Out after 48 bars | 14 | +0.03 / +0.36 / -0.58 | 57% / 71% / 0% | -0.04 / +0.39 / -0.59 | 0.70 | no |
| Channels and breakouts | Trailing stop, 3 ATR | 14 | +0.13 / +0.42 / -0.15 | 71% / 79% / 21% | +0.08 / +0.43 / -0.19 | 0.73 | no |
| Channels and breakouts | Trailing stop, 5 ATR | 14 | +0.39 / +0.55 / -0.21 | 93% / 86% / 7% | +0.30 / +0.63 / -0.25 | 0.58 | no |
| Channels and breakouts | Trailing stop, 5% | 14 | +0.12 / -0.80 / -0.04 | 71% / 14% / 36% | +0.10 / -0.85 / -0.10 | 0.87 | no |
| Channels and breakouts | Target 3 ATR, stop 1.5 ATR | 14 | -0.28 / -0.87 / +0.03 | 0% / 7% / 64% | -0.38 / -0.94 / -0.00 | 0.89 | no |
| Channels and breakouts | Target 1.5 ATR, stop 3 ATR | 14 | -0.51 / -1.06 / +0.08 | 0% / 0% / 57% | -0.61 / -1.21 / -0.03 | 0.92 | no |
| Volume and order flow | Out after 12 bars | 10 | -0.35 / -0.67 / +0.17 | 20% / 10% / 70% | -0.44 / -0.85 / +0.08 | 0.63 | no |
| Volume and order flow | Out after 48 bars | 10 | +0.24 / +0.04 / -0.35 | 70% / 60% / 10% | +0.10 / -0.01 / -0.45 | 0.28 | no |
| Volume and order flow | Trailing stop, 3 ATR | 10 | +0.09 / +0.19 / -0.03 | 80% / 70% / 30% | -0.05 / +0.13 / -0.13 | 0.33 | no |
| Volume and order flow | Trailing stop, 5 ATR | 10 | +0.27 / +0.59 / -0.09 | 90% / 100% / 30% | +0.12 / +0.58 / -0.20 | 0.22 | no |
| Volume and order flow | Trailing stop, 5% | 10 | +0.14 / -0.82 / +0.04 | 80% / 0% / 60% | -0.02 / -1.02 / -0.10 | 0.53 | no |
| Volume and order flow | Target 3 ATR, stop 1.5 ATR | 10 | -0.53 / -0.98 / +0.07 | 10% / 0% / 80% | -0.65 / -1.12 / -0.03 | 0.48 | no |
| Volume and order flow | Target 1.5 ATR, stop 3 ATR | 10 | -0.72 / -1.09 / +0.23 | 0% / 0% / 100% | -0.88 / -1.25 / +0.11 | 0.53 | no |
| Mean reversion | Out after 12 bars | 11 | +0.20 / +0.07 / +0.19 | 100% / 82% / 64% | +0.17 / +0.05 / +0.10 | 0.98 | **helps** |
| Mean reversion | Out after 48 bars | 11 | +0.40 / +0.52 / -0.11 | 100% / 100% / 27% | +0.45 / +0.56 / -0.12 | 0.59 | no |
| Mean reversion | Trailing stop, 3 ATR | 11 | +0.73 / +0.47 / +0.11 | 100% / 100% / 64% | +0.67 / +0.54 / +0.08 | 0.65 | **helps** |
| Mean reversion | Trailing stop, 5 ATR | 11 | +0.67 / +0.98 / -0.10 | 100% / 100% / 27% | +0.59 / +0.96 / -0.14 | 0.49 | no |
| Mean reversion | Trailing stop, 5% | 11 | +0.65 / -0.06 / +0.27 | 100% / 45% / 82% | +0.61 / -0.15 / +0.21 | 0.83 | no |
| Mean reversion | Target 3 ATR, stop 1.5 ATR | 11 | +0.39 / -0.00 / +0.27 | 100% / 45% / 73% | +0.30 / -0.16 / +0.21 | 0.80 | no |
| Mean reversion | Target 1.5 ATR, stop 3 ATR | 11 | +0.18 / -0.11 / +0.24 | 100% / 45% / 91% | +0.13 / -0.18 / +0.17 | 0.92 | no |
| Controls (no skill by construction) | Out after 12 bars | 14 | -0.49 / -0.94 / +0.43 | 36% / 21% / 86% | -0.63 / -1.13 / +0.35 | 0.92 | no |
| Controls (no skill by construction) | Out after 48 bars | 14 | -0.23 / -0.14 / -0.03 | 36% / 43% / 50% | -0.26 / -0.31 / -0.16 | 0.56 | no |
| Controls (no skill by construction) | Trailing stop, 3 ATR | 14 | -0.06 / -0.24 / +0.32 | 50% / 36% / 86% | -0.18 / -0.39 / +0.25 | 0.64 | no |
| Controls (no skill by construction) | Trailing stop, 5 ATR | 14 | +0.02 / +0.01 / +0.24 | 50% / 50% / 86% | -0.04 / -0.04 / +0.08 | 0.47 | no |
| Controls (no skill by construction) | Trailing stop, 5% | 14 | -0.07 / -1.04 / +0.33 | 43% / 14% / 93% | -0.22 / -1.24 / +0.20 | 0.81 | no |
| Controls (no skill by construction) | Target 3 ATR, stop 1.5 ATR | 14 | -0.54 / -1.01 / +0.35 | 29% / 21% / 93% | -0.66 / -1.21 / +0.21 | 0.82 | no |
| Controls (no skill by construction) | Target 1.5 ATR, stop 3 ATR | 14 | -0.61 / -0.90 / +0.39 | 21% / 21% / 93% | -0.70 / -1.09 / +0.28 | 0.88 | no |

## The menu, timeframe by timeframe

Each row is the median over the 78 textbook entries of one timeframe with one exit; the controls' median is in the last columns. Wealth is the ten-coin book at the end of 2020 / 2021 / 2022, each year started at 1.00. The result per trade is after costs, in basis points (100 = 1%).

**5m**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 0.01 / 0.01 / 0.00 | -24 / -20 / -26 | 24% | 63332 | 49% | 15% / 17% / 4% | 0.02 / 0.02 / 0.00 | -19 / -16 / -27 | 21% / 0% / 7% |
| Out after 12 bars | 0.02 / 0.02 / 0.01 | -22 / -21 / -25 | 34% | 50756 | 21% | 26% / 12% / 9% | 0.01 / 0.02 / 0.01 | -22 / -21 / -26 | 21% / 7% / 14% |
| Out after 48 bars | 0.11 / 0.21 / 0.03 | -18 / -11 / -29 | 42% | 32102 | 53% | 10% / 8% / 3% | 0.14 / 0.28 / 0.03 | -16 / -9 / -29 | 7% / 7% / 0% |
| Trailing stop, 3 ATR | 0.04 / 0.05 / 0.02 | -24 / -20 / -29 | 29% | 38873 | 46% | 0% / 0% / 0% | 0.04 / 0.04 / 0.02 | -23 / -21 / -29 | 7% / 0% / 0% |
| Trailing stop, 5 ATR | 0.13 / 0.21 / 0.06 | -21 / -14 / -30 | 36% | 27126 | 59% | 5% / 0% / 5% | 0.13 / 0.23 / 0.05 | -19 / -10 / -30 | 0% / 0% / 0% |
| Trailing stop, 5% | 0.24 / 0.24 / 0.06 | -17 / -13 / -33 | 43% | 22218 | 68% | 3% / 0% / 3% | 0.28 / 0.30 / 0.06 | -15 / -12 / -35 | 0% / 0% / 0% |
| Target 3 ATR, stop 1.5 ATR | 0.02 / 0.03 / 0.02 | -23 / -22 / -26 | 35% | 45437 | 27% | 0% / 0% / 1% | 0.01 / 0.01 / 0.01 | -24 / -24 / -27 | 7% / 0% / 0% |
| Target 1.5 ATR, stop 3 ATR | 0.02 / 0.02 / 0.02 | -23 / -23 / -25 | 51% | 45607 | 22% | 6% / 4% / 5% | 0.01 / 0.01 / 0.01 | -22 / -23 / -25 | 7% / 0% / 0% |

**15m**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 0.22 / 0.46 / 0.09 | -19 / -8 / -29 | 28% | 22029 | 49% | 13% / 24% / 4% | 0.32 / 0.96 / 0.11 | -14 / +1 / -31 | 7% / 14% / 14% |
| Out after 12 bars | 0.27 / 0.33 / 0.20 | -20 / -16 / -27 | 40% | 17456 | 22% | 9% / 22% / 1% | 0.26 / 0.51 / 0.15 | -20 / -14 / -28 | 21% / 14% / 14% |
| Out after 48 bars | 0.72 / 1.57 / 0.19 | -4 / +16 / -39 | 46% | 10573 | 53% | 14% / 10% / 9% | 0.80 / 1.57 / 0.20 | -3 / +19 / -37 | 0% / 7% / 21% |
| Trailing stop, 3 ATR | 0.44 / 0.62 / 0.24 | -14 / -6 / -33 | 33% | 12357 | 48% | 3% / 0% / 4% | 0.46 / 0.73 / 0.18 | -13 / -1 / -35 | 0% / 0% / 7% |
| Trailing stop, 5 ATR | 0.87 / 1.35 / 0.28 | +0 / +19 / -39 | 39% | 8763 | 60% | 8% / 3% / 4% | 0.81 / 1.57 / 0.22 | +0 / +29 / -43 | 0% / 0% / 7% |
| Trailing stop, 5% | 0.92 / 0.66 / 0.28 | +2 / -7 / -42 | 43% | 8195 | 63% | 1% / 0% / 1% | 0.83 / 0.79 / 0.23 | +1 / +1 / -44 | 0% / 0% / 0% |
| Target 3 ATR, stop 1.5 ATR | 0.30 / 0.31 / 0.25 | -21 / -20 / -27 | 37% | 15004 | 28% | 1% / 1% / 15% | 0.23 / 0.36 / 0.18 | -23 / -18 / -29 | 0% / 0% / 0% |
| Target 1.5 ATR, stop 3 ATR | 0.31 / 0.28 / 0.25 | -19 / -20 / -27 | 54% | 15538 | 22% | 4% / 10% / 15% | 0.30 / 0.43 / 0.19 | -18 / -15 / -28 | 0% / 0% / 14% |

**30m**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 0.69 / 1.40 / 0.29 | -10 / +13 / -32 | 30% | 10489 | 49% | 27% / 36% / 3% | 0.94 / 1.82 / 0.21 | +7 / +28 / -41 | 0% / 14% / 21% |
| Out after 12 bars | 0.56 / 0.99 / 0.39 | -16 / +1 / -31 | 43% | 8807 | 22% | 5% / 29% / 3% | 0.56 / 0.96 / 0.33 | -18 / +1 / -34 | 14% / 14% / 0% |
| Out after 48 bars | 1.35 / 2.84 / 0.39 | +22 / +73 / -46 | 48% | 5366 | 53% | 8% / 9% / 5% | 1.36 / 3.71 / 0.26 | +25 / +68 / -59 | 7% / 36% / 14% |
| Trailing stop, 3 ATR | 1.31 / 1.82 / 0.41 | +22 / +39 / -38 | 36% | 5985 | 49% | 12% / 3% / 5% | 1.14 / 1.49 / 0.44 | +14 / +41 / -39 | 0% / 7% / 0% |
| Trailing stop, 5 ATR | 2.01 / 4.14 / 0.38 | +57 / +120 / -53 | 41% | 4288 | 60% | 19% / 15% / 0% | 1.62 / 4.11 / 0.38 | +48 / +118 / -57 | 7% / 21% / 7% |
| Trailing stop, 5% | 1.57 / 1.39 / 0.38 | +38 / +24 / -57 | 41% | 4535 | 57% | 5% / 0% / 1% | 1.38 / 1.17 / 0.40 | +37 / +29 / -55 | 0% / 7% / 0% |
| Target 3 ATR, stop 1.5 ATR | 0.63 / 0.99 / 0.44 | -14 / +2 / -28 | 39% | 7300 | 29% | 1% / 0% / 13% | 0.63 / 0.86 / 0.38 | -15 / -0 / -32 | 0% / 7% / 7% |
| Target 1.5 ATR, stop 3 ATR | 0.68 / 0.84 / 0.44 | -12 / -6 / -28 | 55% | 7890 | 23% | 15% / 3% / 12% | 0.71 / 0.75 / 0.42 | -12 / -5 / -29 | 0% / 0% / 14% |

**1h**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 1.37 / 2.78 / 0.46 | +22 / +73 / -34 | 33% | 5165 | 50% | 46% / 47% / 4% | 1.31 / 2.13 / 0.33 | +38 / +54 / -51 | 29% / 7% / 14% |
| Out after 12 bars | 1.01 / 1.30 / 0.57 | +3 / +20 / -39 | 46% | 4272 | 21% | 23% / 22% / 5% | 0.92 / 1.14 / 0.65 | -2 / +15 / -38 | 7% / 7% / 0% |
| Out after 48 bars | 2.02 / 3.61 / 0.44 | +83 / +151 / -69 | 49% | 2700 | 54% | 24% / 9% / 6% | 1.78 / 2.42 / 0.48 | +94 / +152 / -66 | 21% / 0% / 7% |
| Trailing stop, 3 ATR | 2.36 / 3.27 / 0.45 | +101 / +133 / -62 | 37% | 2853 | 49% | 36% / 6% / 1% | 2.21 / 1.56 / 0.46 | +85 / +109 / -69 | 14% / 0% / 0% |
| Trailing stop, 5 ATR | 2.87 / 4.29 / 0.51 | +188 / +223 / -72 | 42% | 2150 | 61% | 44% / 0% / 3% | 2.82 / 2.45 / 0.42 | +162 / +209 / -94 | 29% / 0% / 7% |
| Trailing stop, 5% | 2.18 / 1.76 / 0.52 | +110 / +60 / -67 | 39% | 2614 | 50% | 4% / 0% / 1% | 2.01 / 1.22 / 0.48 | +102 / +36 / -74 | 14% / 0% / 0% |
| Target 3 ATR, stop 1.5 ATR | 1.04 / 1.29 / 0.56 | +8 / +26 / -39 | 40% | 3540 | 28% | 3% / 1% / 5% | 1.14 / 0.97 / 0.58 | +14 / +4 / -42 | 0% / 0% / 0% |
| Target 1.5 ATR, stop 3 ATR | 0.98 / 1.13 / 0.68 | +0 / +15 / -31 | 56% | 3826 | 23% | 5% / 4% / 17% | 1.02 / 0.88 / 0.59 | +2 / -1 / -34 | 0% / 0% / 14% |

**2h**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 1.95 / 3.42 / 0.58 | +90 / +166 / -50 | 35% | 2566 | 50% | 44% / 51% / 1% | 1.49 / 2.62 / 0.44 | +115 / +113 / -71 | 0% / 0% / 7% |
| Out after 12 bars | 1.27 / 1.59 / 0.74 | +36 / +90 / -43 | 48% | 2096 | 21% | 23% / 22% / 6% | 1.30 / 1.26 / 0.58 | +23 / +32 / -60 | 7% / 7% / 0% |
| Out after 48 bars | 2.45 / 3.75 / 0.59 | +227 / +304 / -106 | 50% | 1318 | 52% | 17% / 6% / 5% | 1.87 / 3.30 / 0.45 | +153 / +303 / -129 | 0% / 0% / 0% |
| Trailing stop, 3 ATR | 2.70 / 3.24 / 0.59 | +227 / +282 / -93 | 38% | 1423 | 47% | 23% / 4% / 3% | 2.09 / 2.50 / 0.49 | +196 / +263 / -114 | 7% / 0% / 0% |
| Trailing stop, 5 ATR | 2.99 / 3.34 / 0.55 | +367 / +385 / -132 | 41% | 1070 | 59% | 35% / 3% / 4% | 2.67 / 2.99 / 0.41 | +333 / +480 / -169 | 14% / 0% / 0% |
| Trailing stop, 5% | 2.39 / 1.72 / 0.60 | +197 / +85 / -90 | 37% | 1542 | 41% | 17% / 1% / 0% | 2.07 / 1.45 / 0.46 | +152 / +68 / -111 | 7% / 0% / 0% |
| Target 3 ATR, stop 1.5 ATR | 1.32 / 1.36 / 0.70 | +49 / +55 / -58 | 41% | 1759 | 27% | 4% / 1% / 3% | 1.16 / 1.29 / 0.53 | +27 / +58 / -80 | 0% / 0% / 0% |
| Target 1.5 ATR, stop 3 ATR | 1.10 / 1.25 / 0.73 | +16 / +40 / -43 | 57% | 1935 | 23% | 6% / 3% / 4% | 1.08 / 1.16 / 0.55 | +15 / +29 / -66 | 0% / 7% / 0% |

**4h**

| Exit | Wealth 20 / 21 / 22 | Per trade, bp | Win rate | Trips, 3 years | Time in market | Share with timing skill (p <= 0.10) | Controls: wealth | Controls: per trade, bp | Controls: share with skill |
|---|---|---|---|---|---|---|---|---|---|
| The rule's own exit | 2.45 / 4.65 / 0.66 | +203 / +370 / -60 | 36% | 1246 | 50% | 45% / 53% / 3% | 2.20 / 3.43 / 0.45 | +239 / +412 / -116 | 14% / 14% / 7% |
| Out after 12 bars | 1.52 / 1.86 / 0.78 | +110 / +154 / -64 | 49% | 1028 | 20% | 28% / 12% / 14% | 1.30 / 1.38 / 0.74 | +68 / +120 / -77 | 21% / 7% / 14% |
| Out after 48 bars | 2.07 / 3.81 / 0.47 | +407 / +630 / -228 | 50% | 648 | 52% | 18% / 10% / 3% | 1.97 / 4.58 / 0.48 | +453 / +733 / -284 | 0% / 7% / 7% |
| Trailing stop, 3 ATR | 2.62 / 4.86 / 0.68 | +557 / +746 / -126 | 39% | 703 | 46% | 22% / 15% / 0% | 2.08 / 3.81 / 0.56 | +494 / +682 / -190 | 21% / 7% / 7% |
| Trailing stop, 5 ATR | 2.96 / 5.96 / 0.60 | +832 / +1065 / -177 | 44% | 534 | 59% | 42% / 10% / 6% | 2.33 / 5.11 / 0.50 | +677 / +1018 / -261 | 14% / 0% / 0% |
| Trailing stop, 5% | 2.61 / 1.63 / 0.71 | +381 / +153 / -88 | 38% | 891 | 30% | 56% / 3% / 1% | 2.04 / 1.40 / 0.68 | +331 / +94 / -111 | 29% / 0% / 7% |
| Target 3 ATR, stop 1.5 ATR | 1.44 / 1.48 / 0.76 | +133 / +119 / -72 | 42% | 852 | 26% | 8% / 0% / 4% | 1.35 / 1.38 / 0.70 | +132 / +116 / -95 | 7% / 0% / 0% |
| Target 1.5 ATR, stop 3 ATR | 1.19 / 1.25 / 0.83 | +61 / +77 / -51 | 58% | 932 | 21% | 5% / 1% / 18% | 1.23 / 1.36 / 0.71 | +98 / +112 / -79 | 14% / 0% / 7% |

## The roster named before the run

The thirteen bare rules that passed the three-year rule in round three, each with its own exit and the seven items. A bold wealth triple is a cell that passes the three-year rule here.

| Timeframe | Entry | The rule's own exit | Out after 12 bars | Out after 48 bars | Trailing stop, 3 ATR | Trailing stop, 5 ATR | Trailing stop, 5% | Target 3 ATR, stop 1.5 ATR | Target 1.5 ATR, stop 3 ATR |
|---|---|---|---|---|---|---|---|---|---|
| 4h | `atr_channel(20,2)` | **2.27 / 3.35 / 1.00** | 1.87 / 1.98 / 1.01 | 2.36 / 5.65 / 0.50 | 2.52 / 6.23 / 0.74 | 4.10 / 6.62 / 0.71 | 2.59 / 1.62 / 0.80 | 1.76 / 1.47 / 0.85 | 1.46 / 1.49 / 0.92 |
| 4h | `keltner(20,2)` | **2.26 / 3.98 / 1.04** | 1.66 / 1.99 / 1.05 | 1.91 / 7.06 / 0.56 | 2.17 / 6.65 / 0.80 | 3.35 / 6.78 / 0.79 | 2.22 / 1.66 / 0.87 | 1.49 / 1.68 / 0.87 | 1.37 / 1.41 / 1.01 |
| 4h | `range_expansion(20,1.5)` | **2.46 / 3.81 / 1.03** | **2.04 / 2.36 / 1.02** | 3.22 / 6.60 / 0.49 | 2.89 / 6.76 / 0.81 | 4.34 / 7.34 / 0.74 | 2.76 / 1.84 / 0.87 | **1.84 / 1.58 / 1.04** | 1.47 / 1.56 / 1.06 |
| 2h | `rsi2_pullback(200,2,10,5)` | **1.20 / 1.38 / 0.92** | 1.45 / 1.43 / 0.81 | 2.41 / 3.79 / 0.61 | 1.82 / 4.12 / 0.78 | 2.24 / 4.24 / 0.75 | 1.40 / 1.77 / 0.79 | 1.04 / 1.81 / 0.75 | 1.04 / 1.85 / 0.76 |
| 2h | `ibs_revert(0.2,0.8)` | **1.06 / 2.37 / 0.27** | 1.36 / 3.50 / 0.25 | 2.38 / 9.90 / 0.32 | 3.30 / 10.15 / 0.35 | 2.95 / 9.27 / 0.31 | 3.07 / 4.50 / 0.30 | 2.28 / 3.63 / 0.29 | 2.02 / 4.24 / 0.30 |
| 2h | `cvd_trend(50)` | **2.04 / 4.82 / 0.77** | 1.56 / 1.94 / 0.80 | 2.48 / 3.30 / 0.65 | 2.67 / 2.57 / 0.69 | 2.97 / 2.99 / 0.68 | 2.46 / 1.98 / 0.65 | 1.44 / 1.36 / 0.70 | 1.35 / 1.40 / 0.83 |
| 1h | `hma_cross(21,55)` | **3.63 / 8.26 / 0.45** | 1.99 / 2.68 / 0.41 | 3.07 / 7.85 / 0.39 | 4.56 / 5.62 / 0.36 | 4.36 / 7.12 / 0.37 | 4.20 / 3.31 / 0.39 | 1.51 / 1.73 / 0.39 | 1.51 / 1.73 / 0.55 |
| 1h | `zlema_cross(21,55)` | **3.01 / 5.38 / 0.53** | 2.14 / 2.27 / 0.57 | 3.23 / 5.90 / 0.30 | 3.90 / 3.66 / 0.42 | 4.37 / 4.65 / 0.44 | 3.70 / 2.34 / 0.46 | 1.41 / 1.82 / 0.50 | 1.38 / 1.43 / 0.80 |
| 1h | `range_expansion(20,1.5)` | **1.51 / 2.63 / 0.86** | 1.18 / 1.90 / 0.68 | 2.61 / 3.68 / 0.72 | 2.53 / 3.08 / 0.77 | 3.08 / 3.99 / 0.79 | 2.33 / 1.80 / 0.86 | 1.17 / 1.54 / 0.83 | 1.12 / 1.40 / 0.88 |
| 1h | `rsi2_pullback(200,2,10,5)` | **1.24 / 1.44 / 0.82** | 1.63 / 1.58 / 0.81 | 2.11 / 3.72 / 0.81 | 2.37 / 3.98 / 0.80 | 2.83 / 3.86 / 0.81 | 2.32 / 2.52 / 0.78 | 1.50 / 1.46 / 0.80 | 1.56 / 1.24 / 0.73 |
| 1h | `cvd_trend(50)` | **1.71 / 3.59 / 0.55** | 1.07 / 2.01 / 0.62 | **2.38 / 4.59 / 0.67** | 1.97 / 4.30 / 0.62 | 2.81 / 3.89 / 0.66 | 2.10 / 1.97 / 0.59 | 1.06 / 1.49 / 0.67 | 0.99 / 1.45 / 0.68 |
| 30m | `dema_cross(21,55)` | **2.28 / 4.57 / 0.47** | 0.77 / 1.34 / 0.49 | 1.65 / 2.89 / 0.56 | 2.14 / 2.68 / 0.60 | 3.02 / 6.02 / 0.43 | 2.66 / 1.56 / 0.42 | 1.06 / 1.40 / 0.77 | 1.01 / 1.23 / 0.65 |
| 30m | `linreg_slope(50)` | **3.54 / 4.75 / 0.70** | 1.11 / 1.18 / 0.72 | 1.44 / 1.46 / 0.51 | 1.67 / 1.85 / 0.80 | 2.10 / 3.12 / 0.64 | 2.24 / 1.39 / 0.61 | 1.01 / 1.14 / 0.75 | 1.22 / 0.98 / 0.76 |

## What the levels are in percent

A level of k ATR is a different percentage on each timeframe and coin. The median ATR(22) at the deciding close, as a share of price, over all trades of the baseline rules, and what the menu's levels come to:

| Timeframe | Median ATR(22) | Middle 80% of trades | 1.5 ATR | 3 ATR | 5 ATR |
|---|---|---|---|---|---|
| 5m | 0.36% | 0.19% to 0.80% | 0.55% | 1.09% | 1.82% |
| 15m | 0.66% | 0.35% to 1.40% | 0.99% | 1.98% | 3.29% |
| 30m | 0.95% | 0.52% to 2.00% | 1.43% | 2.86% | 4.77% |
| 1h | 1.38% | 0.77% to 2.85% | 2.07% | 4.14% | 6.89% |
| 2h | 1.99% | 1.14% to 4.02% | 2.98% | 5.96% | 9.94% |
| 4h | 2.89% | 1.70% to 5.62% | 4.34% | 8.67% | 14.45% |

## Targets, stops, and fills

For the two bracket items, pooled over the real entries of a timeframe: how trades ended, what each ending made after costs, and where the fill landed against the level. Exits are decided on a close and filled at the next open, so a stop fills past its level; *fill past the stop* is that distance in ATR (negative is worse than the level). *High touched the target* counts trades where a bar's high reached the target while the trade was held; *touched, not taken* is the share where it did and the trade still did not end on the target, with what those trades made. A resting limit order would have been filled on those; nothing here books that fill.

**Target 3 ATR, stop 1.5 ATR**

| Timeframe | Trips | Ended on target / stop / time | Per trade, bp, by ending | Per trade, bp, all | Fill past the stop, ATR | Deciding close past the stop, ATR | Fill past the target, ATR | High touched the target | Touched, not taken | Per trade, bp, touched and not taken |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 4,125,098 | 31% / 61% / 9% | +140 / -113 / +16 | -24 | -0.49 | -0.51 | 0.64 | 35% | 5% | -40 |
| 15m | 1,346,088 | 31% / 59% / 10% | +270 / -186 / +44 | -23 | -0.52 | -0.53 | 0.70 | 36% | 5% | -46 |
| 30m | 663,443 | 32% / 58% / 11% | +397 / -257 / +66 | -15 | -0.55 | -0.55 | 0.71 | 37% | 5% | -40 |
| 1h | 325,379 | 32% / 57% / 11% | +567 / -353 / +96 | -5 | -0.53 | -0.53 | 0.70 | 38% | 5% | -61 |
| 2h | 162,598 | 34% / 56% / 10% | +798 / -492 / +147 | +10 | -0.53 | -0.53 | 0.67 | 38% | 4% | -52 |
| 4h | 80,041 | 35% / 54% / 10% | +1126 / -681 / +253 | +53 | -0.50 | -0.50 | 0.66 | 40% | 4% | -53 |

**Target 1.5 ATR, stop 3 ATR**

| Timeframe | Trips | Ended on target / stop / time | Per trade, bp, by ending | Per trade, bp, all | Fill past the stop, ATR | Deciding close past the stop, ATR | Fill past the target, ATR | High touched the target | Touched, not taken | Per trade, bp, touched and not taken |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 4,352,320 | 50% / 24% / 27% | +67 / -179 / -55 | -24 | -0.64 | -0.66 | 0.54 | 59% | 9% | -66 |
| 15m | 1,441,987 | 49% / 22% / 29% | +142 / -305 / -77 | -22 | -0.68 | -0.68 | 0.58 | 59% | 10% | -92 |
| 30m | 713,093 | 48% / 22% / 30% | +215 / -420 / -100 | -17 | -0.70 | -0.69 | 0.61 | 59% | 10% | -112 |
| 1h | 353,510 | 49% / 21% / 30% | +316 / -574 / -141 | -7 | -0.67 | -0.67 | 0.62 | 59% | 10% | -145 |
| 2h | 175,299 | 49% / 20% / 30% | +450 / -789 / -201 | +2 | -0.63 | -0.63 | 0.61 | 59% | 10% | -196 |
| 4h | 87,456 | 51% / 20% / 30% | +636 / -1081 / -283 | +26 | -0.57 | -0.57 | 0.58 | 60% | 9% | -278 |

## How far trades go for and against

The baseline rules (own exit), pooled over the ten coins in units of ATR(22) at the decision, against the entry fill. *Worst first* is the share of trades whose lowest point came before their highest. *Winners went against by* is how far below the entry the typical winner fell, and the depth only one winner in ten exceeded. These are the raw material for setting a stop from past trades; nothing here is calibrated yet.

| Timeframe | Family | Trips | Win rate | Median best, ATR | Median worst, ATR | Worst first | Winners went against by (median), ATR | One winner in ten went against by more than, ATR | Losers' median best, ATR | Bars held: winners / losers |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | Moving-average rules | 1,995,603 | 20% | 1.07 | -1.07 | 31% | -0.54 | -1.80 | 0.70 | 36 / 6 |
| 5m | Trend oscillators | 1,866,158 | 20% | 0.76 | -0.80 | 31% | -0.35 | -1.14 | 0.52 | 16 / 3 |
| 5m | Channels and breakouts | 743,522 | 21% | 1.18 | -1.08 | 34% | -0.53 | -1.61 | 0.77 | 28 / 7 |
| 5m | Volume and order flow | 1,507,657 | 19% | 0.73 | -0.78 | 30% | -0.35 | -1.18 | 0.51 | 19 / 3 |
| 5m | Mean reversion | 921,974 | 36% | 0.78 | -0.88 | 36% | -0.41 | -1.77 | 0.50 | 4 / 4 |
| 5m | Controls (no skill by construction) | 1,357,250 | 30% | 0.92 | -0.94 | 41% | -0.46 | -2.00 | 0.58 | 8 / 5 |
| 15m | Moving-average rules | 651,873 | 24% | 1.06 | -1.05 | 31% | -0.54 | -1.76 | 0.65 | 33 / 6 |
| 15m | Trend oscillators | 633,628 | 24% | 0.74 | -0.78 | 30% | -0.36 | -1.12 | 0.48 | 14 / 3 |
| 15m | Channels and breakouts | 273,159 | 23% | 1.12 | -1.03 | 32% | -0.52 | -1.57 | 0.70 | 27 / 6 |
| 15m | Volume and order flow | 513,769 | 22% | 0.70 | -0.76 | 29% | -0.35 | -1.13 | 0.47 | 17 / 3 |
| 15m | Mean reversion | 304,090 | 48% | 0.76 | -0.85 | 36% | -0.42 | -1.70 | 0.43 | 4 / 4 |
| 15m | Controls (no skill by construction) | 454,828 | 38% | 0.89 | -0.92 | 41% | -0.46 | -1.89 | 0.52 | 7 / 5 |
| 30m | Moving-average rules | 317,805 | 26% | 1.06 | -1.04 | 31% | -0.55 | -1.75 | 0.62 | 33 / 6 |
| 30m | Trend oscillators | 316,350 | 26% | 0.74 | -0.78 | 30% | -0.37 | -1.11 | 0.45 | 13 / 3 |
| 30m | Channels and breakouts | 143,391 | 25% | 1.10 | -0.99 | 33% | -0.51 | -1.51 | 0.64 | 26 / 5 |
| 30m | Volume and order flow | 257,317 | 25% | 0.69 | -0.75 | 29% | -0.35 | -1.13 | 0.44 | 16 / 3 |
| 30m | Mean reversion | 149,249 | 53% | 0.75 | -0.85 | 35% | -0.42 | -1.66 | 0.40 | 3 / 5 |
| 30m | Controls (no skill by construction) | 227,780 | 41% | 0.89 | -0.92 | 41% | -0.46 | -1.89 | 0.48 | 7 / 5 |
| 1h | Moving-average rules | 153,741 | 28% | 1.09 | -1.02 | 32% | -0.53 | -1.72 | 0.62 | 31 / 6 |
| 1h | Trend oscillators | 156,018 | 29% | 0.75 | -0.76 | 30% | -0.36 | -1.09 | 0.45 | 12 / 3 |
| 1h | Channels and breakouts | 74,427 | 28% | 1.10 | -0.94 | 34% | -0.49 | -1.50 | 0.61 | 25 / 5 |
| 1h | Volume and order flow | 125,880 | 28% | 0.69 | -0.72 | 30% | -0.35 | -1.10 | 0.43 | 16 / 2 |
| 1h | Mean reversion | 73,200 | 56% | 0.73 | -0.87 | 34% | -0.44 | -1.65 | 0.38 | 3 / 5 |
| 1h | Controls (no skill by construction) | 115,208 | 44% | 0.90 | -0.91 | 41% | -0.46 | -1.91 | 0.47 | 7 / 5 |
| 2h | Moving-average rules | 74,973 | 30% | 1.11 | -1.04 | 32% | -0.53 | -1.74 | 0.60 | 30 / 6 |
| 2h | Trend oscillators | 76,996 | 31% | 0.74 | -0.76 | 30% | -0.36 | -1.08 | 0.43 | 12 / 3 |
| 2h | Channels and breakouts | 39,600 | 30% | 1.07 | -0.91 | 34% | -0.48 | -1.47 | 0.56 | 22 / 4 |
| 2h | Volume and order flow | 61,205 | 29% | 0.69 | -0.73 | 30% | -0.35 | -1.08 | 0.40 | 16 / 2 |
| 2h | Mean reversion | 35,291 | 59% | 0.73 | -0.88 | 36% | -0.45 | -1.69 | 0.36 | 3 / 6 |
| 2h | Controls (no skill by construction) | 57,765 | 46% | 0.89 | -0.94 | 42% | -0.48 | -1.98 | 0.45 | 7 / 6 |
| 4h | Moving-average rules | 36,393 | 32% | 1.16 | -1.02 | 33% | -0.56 | -1.75 | 0.61 | 29 / 6 |
| 4h | Trend oscillators | 37,666 | 33% | 0.78 | -0.75 | 31% | -0.37 | -1.09 | 0.44 | 11 / 3 |
| 4h | Channels and breakouts | 21,193 | 32% | 1.08 | -0.86 | 36% | -0.45 | -1.43 | 0.53 | 18 / 4 |
| 4h | Volume and order flow | 30,375 | 31% | 0.69 | -0.71 | 30% | -0.34 | -1.06 | 0.40 | 15 / 2 |
| 4h | Mean reversion | 17,243 | 60% | 0.70 | -0.88 | 34% | -0.45 | -1.61 | 0.36 | 3 / 6 |
| 4h | Controls (no skill by construction) | 29,303 | 48% | 0.94 | -0.95 | 41% | -0.48 | -1.89 | 0.46 | 7 / 6 |

## How long trades last

Clock time held, per timeframe and exit, over the real entries. Hold time is an outcome, known only after the trade. A rule that cuts losers and lets winners run always shows short losers and long winners; that is not a reason to skip short trades, which nobody can do in advance.

| Timeframe | Exit | Median hold | Winners / losers | Trips: under 2h / 2h-24h / 1-7d / over 7d | Result per trip in each band, bp |
|---|---|---|---|---|---|
| 5m | The rule's own exit | 0.5h | 1.5h / 0.3h | 85% / 15% / 0% / 0% | -41 / +72 / +855 / - |
| 5m | Out after 12 bars | 1.0h | 1.0h / 1.0h | 100% / 0% / 0% / 0% | -22 / - / - / - |
| 5m | Out after 48 bars | 4.0h | 4.0h / 4.0h | 0% / 100% / 0% / 0% | - / -19 / - / - |
| 5m | Trailing stop, 3 ATR | 2.3h | 4.5h / 1.8h | 42% / 58% / 0% / 0% | -127 / +51 / - / - |
| 5m | Trailing stop, 5 ATR | 5.4h | 8.0h / 3.8h | 11% / 89% / 0% / 0% | -255 / +9 / - / - |
| 5m | Trailing stop, 5% | 8.0h | 8.0h / 8.0h | 4% / 96% / 0% / 0% | -391 / -6 / - / - |
| 5m | Target 3 ATR, stop 1.5 ATR | 1.0h | 1.5h / 0.8h | 73% / 27% / 0% / 0% | -36 / +9 / - / - |
| 5m | Target 1.5 ATR, stop 3 ATR | 1.1h | 0.7h / 1.9h | 72% / 28% / 0% / 0% | -12 / -54 / - / - |
| 15m | The rule's own exit | 1.5h | 4.0h / 1.0h | 57% / 41% / 1% / 0% | -62 / +16 / +686 / +4746 |
| 15m | Out after 12 bars | 3.0h | 3.0h / 3.0h | 0% / 100% / 0% / 0% | - / -21 / - / - |
| 15m | Out after 48 bars | 12.0h | 12.0h / 12.0h | 0% / 100% / 0% / 0% | - / -9 / - / - |
| 15m | Trailing stop, 3 ATR | 7.8h | 14.5h / 5.5h | 6% / 88% / 5% / 0% | -294 / -40 / +673 / - |
| 15m | Trailing stop, 5 ATR | 17.5h | 24.0h / 11.5h | 1% / 63% / 36% / 0% | -504 / -241 / +413 / - |
| 15m | Trailing stop, 5% | 24.0h | 24.0h / 15.5h | 3% / 43% / 54% / 0% | -485 / -236 / +180 / - |
| 15m | Target 3 ATR, stop 1.5 ATR | 3.2h | 4.8h / 2.8h | 30% / 70% / 0% / 0% | -83 / +4 / - / - |
| 15m | Target 1.5 ATR, stop 3 ATR | 3.5h | 2.2h / 6.0h | 29% / 71% / 0% / 0% | +55 / -53 / - / - |
| 30m | The rule's own exit | 2.5h | 7.5h / 2.0h | 40% / 55% / 5% / 0% | -73 / -21 / +528 / +3618 |
| 30m | Out after 12 bars | 6.0h | 6.0h / 6.0h | 0% / 100% / 0% / 0% | - / -17 / - / - |
| 30m | Out after 48 bars | 24.0h | 24.0h / 24.0h | 0% / 0% / 100% / 0% | - / - / +16 / - |
| 30m | Trailing stop, 3 ATR | 16.5h | 30.5h / 11.0h | 1% / 67% / 32% / 0% | -440 / -198 / +436 / - |
| 30m | Trailing stop, 5 ATR | 37.0h | 48.0h / 24.0h | 0% / 29% / 70% / 0% | -744 / -507 / +267 / - |
| 30m | Trailing stop, 5% | 29.0h | 48.0h / 18.0h | 2% / 41% / 57% / 0% | -599 / -270 / +211 / - |
| 30m | Target 3 ATR, stop 1.5 ATR | 7.0h | 10.0h / 5.5h | 11% / 78% / 11% / 0% | -133 / -9 / +66 / - |
| 30m | Target 1.5 ATR, stop 3 ATR | 7.0h | 4.5h / 12.0h | 12% / 88% / 0% / 0% | +135 / -37 / - / - |
| 1h | The rule's own exit | 6.0h | 15.0h / 4.0h | 21% / 64% / 15% / 0% | -82 / -70 / +389 / +3270 |
| 1h | Out after 12 bars | 12.0h | 12.0h / 12.0h | 0% / 100% / 0% / 0% | - / -6 / - / - |
| 1h | Out after 48 bars | 48.0h | 48.0h / 48.0h | 0% / 0% / 100% / 0% | - / - / +52 / - |
| 1h | Trailing stop, 3 ATR | 34.0h | 62.0h / 23.0h | 0% / 33% / 67% / 0% | -763 / -431 / +285 / - |
| 1h | Trailing stop, 5 ATR | 74.0h | 96.0h / 48.0h | 0% / 9% / 91% / 0% | -1451 / -840 / +193 / - |
| 1h | Trailing stop, 5% | 34.0h | 67.0h / 22.0h | 1% / 37% / 62% / 0% | -789 / -317 / +234 / - |
| 1h | Target 3 ATR, stop 1.5 ATR | 14.0h | 20.0h / 11.0h | 2% / 66% / 32% / 0% | -223 / -37 / +76 / - |
| 1h | Target 1.5 ATR, stop 3 ATR | 14.0h | 10.0h / 24.0h | 3% / 65% / 32% / 0% | +231 / +48 / -139 / - |
| 2h | The rule's own exit | 12.0h | 28.0h / 8.0h | 0% / 67% / 32% / 2% | - / -119 / +234 / +3017 |
| 2h | Out after 12 bars | 24.0h | 24.0h / 24.0h | 0% / 0% / 100% / 0% | - / - / +23 / - |
| 2h | Out after 48 bars | 96.0h | 96.0h / 96.0h | 0% / 0% / 100% / 0% | - / - / +136 / - |
| 2h | Trailing stop, 3 ATR | 68.0h | 122.0h / 46.0h | 0% / 11% / 79% / 10% | - / -729 / +2 / +2118 |
| 2h | Trailing stop, 5 ATR | 144.0h | 192.0h / 94.0h | 0% / 2% / 56% / 42% | - / -1127 / -611 / +1313 |
| 2h | Trailing stop, 5% | 40.0h | 74.0h / 26.0h | 0% / 31% / 62% / 8% | - / -385 / +161 / +922 |
| 2h | Target 3 ATR, stop 1.5 ATR | 28.0h | 38.0h / 22.0h | 0% / 42% / 58% / 0% | - / -111 / +99 / - |
| 2h | Target 1.5 ATR, stop 3 ATR | 28.0h | 18.0h / 48.0h | 0% / 43% / 57% / 0% | - / +175 / -129 / - |
| 4h | The rule's own exit | 24.0h | 52.0h / 16.0h | 0% / 49% / 45% / 6% | - / -162 / +112 / +2820 |
| 4h | Out after 12 bars | 48.0h | 48.0h / 48.0h | 0% / 0% / 100% / 0% | - / - / +65 / - |
| 4h | Out after 48 bars | 192.0h | 192.0h / 192.0h | 0% / 0% / 0% / 100% | - / - / - / +271 |
| 4h | Trailing stop, 3 ATR | 128.0h | 236.0h / 92.0h | 0% / 3% / 58% / 38% | - / -762 / -451 / +1687 |
| 4h | Trailing stop, 5 ATR | 284.0h | 384.0h / 188.0h | 0% / 0% / 24% / 76% | - / -2106 / -1141 / +1079 |
| 4h | Trailing stop, 5% | 52.0h | 92.0h / 32.0h | 0% / 22% / 67% / 11% | - / -519 / +135 / +1222 |
| 4h | Target 3 ATR, stop 1.5 ATR | 56.0h | 72.0h / 48.0h | 0% / 19% / 67% / 13% | - / -236 / +95 / +265 |
| 4h | Target 1.5 ATR, stop 3 ATR | 56.0h | 36.0h / 96.0h | 0% / 22% / 78% / 0% | - / +386 / -76 / - |

## Return goals

The owner's goals are +1% in a day, +2% in three days and +3% in a week, as goals and not floors. For the ten-coin book of each entry and exit, the share of days (and of overlapping three-day and seven-day windows) that reached the goal, beside the share that lost as much. Each cell is the median over the real entries of the timeframe, for 2020 / 2021 / 2022. Holding the ten coins is the first row of each block. This is a lens: it favours whatever is in the market most, so it is read with the loss share beside it and never used as a pass mark.

**5m**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 45% / 53% / 38% | 30% / 32% / 38% | 48% / 50% / 34% | 26% / 31% / 36% | 52% / 55% / 34% | 24% / 29% / 44% | 0.51% / 0.89% / -0.24% |
| The rule's own exit | 8% / 16% / 8% | 64% / 55% / 68% | 3% / 9% / 2% | 77% / 68% / 81% | 0% / 6% / 0% | 92% / 82% / 96% | -1.40% / -1.15% / -1.61% |
| Out after 12 bars | 5% / 10% / 5% | 55% / 51% / 60% | 1% / 5% / 1% | 74% / 68% / 82% | 0% / 3% / 0% | 91% / 84% / 96% | -1.06% / -1.03% / -1.23% |
| Out after 48 bars | 22% / 32% / 18% | 39% / 38% / 47% | 16% / 26% / 11% | 46% / 43% / 56% | 12% / 21% / 5% | 58% / 51% / 70% | -0.57% / -0.36% / -0.92% |
| Trailing stop, 3 ATR | 15% / 25% / 14% | 52% / 46% / 57% | 8% / 17% / 7% | 60% / 56% / 66% | 3% / 11% / 2% | 74% / 69% / 83% | -0.88% / -0.76% / -1.06% |
| Trailing stop, 5 ATR | 23% / 34% / 21% | 43% / 42% / 49% | 18% / 27% / 15% | 46% / 46% / 53% | 14% / 21% / 7% | 55% / 54% / 67% | -0.51% / -0.36% / -0.77% |
| Trailing stop, 5% | 29% / 37% / 24% | 38% / 39% / 44% | 26% / 30% / 19% | 40% / 42% / 50% | 24% / 25% / 13% | 46% / 48% / 61% | -0.35% / -0.31% / -0.74% |
| Target 3 ATR, stop 1.5 ATR | 5% / 12% / 6% | 51% / 48% / 56% | 2% / 6% / 1% | 72% / 67% / 76% | 0% / 4% / 0% | 90% / 83% / 94% | -1.00% / -0.98% / -1.15% |
| Target 1.5 ATR, stop 3 ATR | 3% / 9% / 4% | 50% / 47% / 56% | 1% / 4% / 1% | 76% / 68% / 78% | 0% / 2% / 0% | 94% / 86% / 96% | -1.03% / -1.01% / -1.12% |

**15m**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 45% / 53% / 38% | 30% / 32% / 39% | 48% / 50% / 34% | 27% / 31% / 36% | 52% / 54% / 33% | 24% / 29% / 44% | 0.51% / 0.88% / -0.24% |
| The rule's own exit | 16% / 25% / 15% | 40% / 41% / 46% | 13% / 21% / 10% | 42% / 41% / 50% | 10% / 17% / 6% | 51% / 46% / 63% | -0.38% / -0.17% / -0.64% |
| Out after 12 bars | 12% / 21% / 11% | 26% / 29% / 28% | 8% / 16% / 7% | 29% / 30% / 36% | 4% / 12% / 3% | 40% / 38% / 50% | -0.35% / -0.29% / -0.45% |
| Out after 48 bars | 28% / 38% / 24% | 30% / 32% / 38% | 27% / 38% / 21% | 27% / 30% / 40% | 29% / 39% / 16% | 30% / 31% / 48% | -0.04% / 0.19% / -0.42% |
| Trailing stop, 3 ATR | 25% / 32% / 21% | 37% / 38% / 41% | 22% / 29% / 18% | 34% / 35% / 42% | 22% / 27% / 13% | 36% / 38% / 51% | -0.19% / -0.07% / -0.38% |
| Trailing stop, 5 ATR | 32% / 38% / 26% | 35% / 36% / 41% | 31% / 38% / 24% | 29% / 34% / 39% | 35% / 37% / 21% | 30% / 34% / 47% | 0.01% / 0.16% / -0.32% |
| Trailing stop, 5% | 34% / 37% / 28% | 33% / 37% / 39% | 33% / 36% / 25% | 30% / 37% / 39% | 36% / 34% / 22% | 31% / 37% / 46% | 0.02% / -0.06% / -0.33% |
| Target 3 ATR, stop 1.5 ATR | 17% / 23% / 16% | 29% / 34% / 32% | 9% / 16% / 9% | 28% / 32% / 33% | 4% / 11% / 5% | 38% / 38% / 42% | -0.30% / -0.30% / -0.37% |
| Target 1.5 ATR, stop 3 ATR | 11% / 20% / 11% | 24% / 28% / 26% | 6% / 13% / 6% | 25% / 31% / 28% | 4% / 9% / 3% | 36% / 39% / 42% | -0.31% / -0.32% / -0.39% |

**30m**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 46% / 53% / 38% | 30% / 32% / 39% | 48% / 50% / 34% | 27% / 31% / 36% | 52% / 55% / 33% | 25% / 30% / 44% | 0.50% / 0.88% / -0.24% |
| The rule's own exit | 21% / 29% / 16% | 31% / 33% / 35% | 19% / 27% / 14% | 30% / 31% / 40% | 21% / 27% / 11% | 30% / 31% / 47% | -0.07% / 0.13% / -0.34% |
| Out after 12 bars | 13% / 22% / 12% | 18% / 21% / 21% | 9% / 21% / 10% | 19% / 21% / 25% | 8% / 22% / 8% | 23% / 21% / 32% | -0.14% / 0.01% / -0.26% |
| Out after 48 bars | 28% / 37% / 25% | 26% / 29% / 33% | 31% / 40% / 25% | 24% / 29% / 34% | 35% / 43% / 22% | 25% / 27% / 39% | 0.12% / 0.35% / -0.24% |
| Trailing stop, 3 ATR | 29% / 33% / 20% | 31% / 33% / 34% | 28% / 37% / 22% | 27% / 30% / 37% | 35% / 36% / 19% | 26% / 27% / 42% | 0.11% / 0.22% / -0.22% |
| Trailing stop, 5 ATR | 33% / 40% / 25% | 29% / 33% / 35% | 35% / 43% / 26% | 26% / 31% / 38% | 41% / 43% / 23% | 25% / 28% / 42% | 0.23% / 0.48% / -0.23% |
| Trailing stop, 5% | 34% / 35% / 24% | 29% / 36% / 37% | 35% / 37% / 24% | 27% / 33% / 39% | 39% / 36% / 23% | 26% / 30% / 45% | 0.17% / 0.12% / -0.24% |
| Target 3 ATR, stop 1.5 ATR | 20% / 25% / 17% | 23% / 27% / 27% | 14% / 25% / 13% | 21% / 25% / 28% | 12% / 22% / 10% | 24% / 25% / 33% | -0.11% / 0.01% / -0.22% |
| Target 1.5 ATR, stop 3 ATR | 15% / 24% / 14% | 17% / 23% / 21% | 10% / 20% / 9% | 16% / 23% / 23% | 9% / 18% / 7% | 18% / 25% / 28% | -0.10% / -0.03% / -0.23% |

**1h**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 45% / 53% / 38% | 30% / 32% / 39% | 48% / 50% / 34% | 27% / 31% / 36% | 52% / 54% / 33% | 25% / 30% / 44% | 0.50% / 0.87% / -0.25% |
| The rule's own exit | 25% / 32% / 17% | 25% / 27% / 27% | 25% / 33% / 17% | 23% / 28% / 32% | 29% / 35% / 14% | 23% / 26% / 41% | 0.11% / 0.33% / -0.19% |
| Out after 12 bars | 13% / 21% / 10% | 11% / 16% / 14% | 14% / 24% / 11% | 10% / 16% / 18% | 17% / 28% / 10% | 12% / 18% / 23% | 0.01% / 0.10% / -0.15% |
| Out after 48 bars | 29% / 39% / 22% | 20% / 27% / 28% | 34% / 42% / 23% | 20% / 28% / 33% | 41% / 45% / 23% | 19% / 26% / 36% | 0.23% / 0.41% / -0.20% |
| Trailing stop, 3 ATR | 29% / 34% / 19% | 26% / 29% / 29% | 32% / 37% / 19% | 24% / 29% / 36% | 39% / 40% / 20% | 22% / 27% / 43% | 0.27% / 0.37% / -0.20% |
| Trailing stop, 5 ATR | 34% / 41% / 24% | 25% / 31% / 30% | 39% / 42% / 24% | 26% / 32% / 37% | 46% / 46% / 25% | 22% / 30% / 39% | 0.33% / 0.46% / -0.16% |
| Trailing stop, 5% | 29% / 33% / 21% | 25% / 29% / 31% | 34% / 34% / 21% | 26% / 30% / 38% | 42% / 38% / 23% | 24% / 28% / 40% | 0.24% / 0.19% / -0.17% |
| Target 3 ATR, stop 1.5 ATR | 19% / 26% / 15% | 17% / 21% / 21% | 21% / 29% / 16% | 16% / 22% / 25% | 21% / 31% / 14% | 16% / 22% / 29% | 0.03% / 0.10% / -0.16% |
| Target 1.5 ATR, stop 3 ATR | 15% / 22% / 14% | 14% / 19% / 15% | 12% / 24% / 14% | 13% / 19% / 19% | 12% / 25% / 11% | 14% / 19% / 20% | 0.00% / 0.06% / -0.10% |

**2h**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 45% / 53% / 38% | 30% / 32% / 39% | 48% / 50% / 34% | 27% / 31% / 37% | 52% / 54% / 33% | 25% / 30% / 44% | 0.49% / 0.87% / -0.25% |
| The rule's own exit | 26% / 33% / 16% | 21% / 24% / 22% | 29% / 35% / 17% | 20% / 26% / 27% | 34% / 39% / 16% | 20% / 26% / 35% | 0.21% / 0.38% / -0.13% |
| Out after 12 bars | 14% / 20% / 11% | 9% / 14% / 12% | 17% / 23% / 12% | 9% / 14% / 14% | 23% / 25% / 14% | 12% / 18% / 20% | 0.08% / 0.15% / -0.08% |
| Out after 48 bars | 28% / 37% / 22% | 19% / 24% / 25% | 34% / 38% / 22% | 18% / 25% / 28% | 42% / 42% / 25% | 18% / 27% / 34% | 0.29% / 0.40% / -0.12% |
| Trailing stop, 3 ATR | 29% / 34% / 19% | 22% / 26% / 25% | 32% / 36% / 19% | 22% / 29% / 30% | 38% / 40% / 21% | 19% / 30% / 36% | 0.31% / 0.37% / -0.12% |
| Trailing stop, 5 ATR | 33% / 41% / 23% | 23% / 28% / 29% | 38% / 41% / 23% | 22% / 31% / 34% | 45% / 43% / 23% | 22% / 32% / 41% | 0.35% / 0.39% / -0.14% |
| Trailing stop, 5% | 26% / 25% / 16% | 20% / 22% / 23% | 31% / 26% / 17% | 19% / 23% / 29% | 38% / 33% / 20% | 20% / 28% / 35% | 0.27% / 0.18% / -0.13% |
| Target 3 ATR, stop 1.5 ATR | 17% / 25% / 14% | 13% / 19% / 16% | 21% / 28% / 15% | 15% / 21% / 18% | 25% / 33% / 17% | 14% / 23% / 25% | 0.08% / 0.11% / -0.09% |
| Target 1.5 ATR, stop 3 ATR | 14% / 20% / 12% | 11% / 15% / 13% | 15% / 25% / 14% | 12% / 17% / 14% | 16% / 29% / 12% | 12% / 19% / 20% | 0.03% / 0.07% / -0.08% |

**4h**

| Exit | Days at +1% or better | Days at -1% or worse | 3 days at +2% | 3 days at -2% | Week at +3% | Week at -3% | Mean day |
|---|---|---|---|---|---|---|---|
| Holding the ten coins | 45% / 53% / 38% | 30% / 32% / 39% | 48% / 50% / 34% | 27% / 31% / 37% | 51% / 53% / 33% | 25% / 30% / 44% | 0.49% / 0.87% / -0.25% |
| The rule's own exit | 27% / 34% / 16% | 20% / 23% / 18% | 31% / 35% / 16% | 18% / 22% / 21% | 35% / 39% / 16% | 19% / 23% / 28% | 0.27% / 0.47% / -0.09% |
| Out after 12 bars | 13% / 18% / 9% | 8% / 12% / 11% | 15% / 20% / 9% | 7% / 11% / 11% | 21% / 25% / 11% | 8% / 13% / 15% | 0.12% / 0.20% / -0.06% |
| Out after 48 bars | 28% / 38% / 22% | 20% / 23% / 26% | 31% / 38% / 19% | 17% / 22% / 28% | 39% / 43% / 22% | 19% / 24% / 33% | 0.26% / 0.43% / -0.18% |
| Trailing stop, 3 ATR | 28% / 35% / 18% | 19% / 24% / 22% | 32% / 34% / 18% | 19% / 25% / 26% | 35% / 39% / 18% | 21% / 29% / 32% | 0.30% / 0.49% / -0.09% |
| Trailing stop, 5 ATR | 33% / 40% / 24% | 22% / 26% / 27% | 36% / 40% / 21% | 20% / 27% / 29% | 42% / 44% / 24% | 22% / 28% / 37% | 0.33% / 0.55% / -0.12% |
| Trailing stop, 5% | 22% / 17% / 12% | 15% / 15% / 15% | 26% / 19% / 13% | 13% / 14% / 19% | 32% / 25% / 14% | 14% / 19% / 23% | 0.29% / 0.15% / -0.09% |
| Target 3 ATR, stop 1.5 ATR | 17% / 22% / 12% | 11% / 16% / 14% | 20% / 24% / 12% | 12% / 17% / 16% | 26% / 30% / 14% | 12% / 20% / 21% | 0.11% / 0.13% / -0.06% |
| Target 1.5 ATR, stop 3 ATR | 13% / 20% / 10% | 9% / 14% / 11% | 14% / 21% / 11% | 9% / 15% / 12% | 17% / 24% / 15% | 9% / 19% / 18% | 0.06% / 0.08% / -0.04% |

## What was not done, and the limits of this round

- **2023 is unread.** The four cells of `rsi2_pullback` at 30m that pass, the only cells of an entry that carries, are written into `config/static_sealed_2023_exits.yaml` before that year is read, as the declaration requires. Whether to read the year is still the owner's decision.
- **Gates at the entry were not tried.** The round-three passers that sit behind a gate need them. That is a second declaration.
- **Finer stops and resting orders.** Every exit is read on a close and filled at the next open. The stop overshoot and the touched-target counts measure what that costs. Reading the same trades on 5m bars, or with an order resting at the level, is the next study, on the 30m pullback rule and the 1h and 4h rules only.
- **Per-coin calibration** (step two) would set stops from earlier trades' excursions. With so little timing in the entries, it has little to work with, and the excursion shapes in ATR are nearly the same across coins and timeframes. It is held until an entry with timing exists to calibrate.
- **One falling year.** 2022 is the only bear market in the data, and every exit lost money in it for the typical rule.
- **Costs.** 12 basis points a side, taker. The brackets' targets would be limit orders in practice; whether the account's real fee tier is lower for them is the owner's question from round three.
- **FX** is still waiting for certified data.
