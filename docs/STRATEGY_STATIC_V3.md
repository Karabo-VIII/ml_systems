# Static layer, round three: expectancy, new ideas, and other coins

**Status (2026-11-26).** This round follows `docs/STRATEGY_STATIC_V2.md`. Crypto, long or cash, 12 basis points a side, 5m to 4h. The years 2020, 2021 and 2022 had all been read before it started, so everything it finds on them is a hypothesis. The test year, 2023, is declared, frozen for, and **not fetched or read**: spending it is the owner's decision. The method is in `docs/STRATEGY_STATIC_METHOD.md` (section "Round three"). The pipeline session reviewed each declaration before it ran, except the expectancy ledger and the ranking-behind-gates declaration, whose outputs it recomputed blind instead. It also recomputed blind, from the declarations' words, cells of the consensus rule, the breadth gate, a clock twin and the one rule that carried to other coins. Every check matched exactly.

## The short version

1. **Expectancy is positive in rising years and negative in the falling year, at every timeframe and for every list.** One round trip of a textbook rule earned, after costs, -0.1% to -0.3% at 5m and 15m in all three years. At 4h it earned +2.0% in 2020, +3.1% in 2021 and -0.65% in 2022. The frozen lists earn more per trade than that at 5m to 2h in the rising years and less at 4h, where their trades are shorter (8 to 9 bars against 15), and they lose 0.3% to 0.4% a trade in 2022. Win rates are 20% to 45%. Winners are about two to four times the size of losers in the rising years and 1.3 to 2.4 times in 2022: the shape of trend following.
2. **The state of the market at entry does not sort good trades from bad inside a year.** Trades taken with the coin, BTC or most coins below a 200-day average still made money in 2020 and 2021. What the state tracks is the year: BTC was below its 200-day average on every scored day of 2022.
3. **A consensus of rules trades far less and beats its typical member, but that is fee relief, not timing.** With an enter/exit band a consensus makes 30% to 65% of its median member's round trips. A consensus of twenty coin flips with the same band does as well at 5m to 30m. Two consensus strategies pass the three-year rule, both the 4h consensus of channel and breakout rules (wealth 2.2, 4.6 and about 1.0 in the three years). Thirteen single rules pass and none of 36 controls does. Those passers are not robust: the same 4h channel cluster shows no timing skill on other coins (point 8).
4. **A faster clock adds nothing to a slow rule.** The 1h, 2h and 4h rules read at the same clock-time lookback on 5m to 2h bars trade 3% to 27% more and end within a few percent of the slow version, in none of 24 comparisons better in all three years. What hurt the fast timeframes in the second pass was the short lookback, not the slow clock; a 4h rule can be run on 15m bars and it stays a 4h rule.
5. **One gate keeps timing value in all three years: the coin against its own 200-bar average, at 30m and 4h.** Breadth (the share of coins above their own average) passes at the same two timeframes and adds nothing on top of the coin's own average. A breadth gate on 50 daily bars behaves like the BTC gate: good in 2021, no timing value in 2022.
6. **The ranking rule behind those gates is the best-looking thing on the ten coins.** Hold the top five coins by three-day return, only when rising, at 4h, behind the coin's own average and breadth: wealth 1.90, 4.58 and 1.08, with a worst fall of 9% in 2022. It was put together after seeing 2022, so it is a hypothesis for 2023.
7. **A 200-day switch turns the falling year into a flat one and costs about a quarter of 2020.** Behind "only while BTC is above its 200-day average" the median 4h rule made 1.81, 4.13 and 1.00, against 2.53, 4.65 and 0.66 alone. Over three years that compounds to about the same wealth with no losing year. The switch flipped 5 times in 2020 and 19 times in 2021, and it was designed after seeing that it avoids 2022.
8. **On thirty other coins the trend rules' timing skill mostly disappears.** At 15m to 4h, 35% and 42% of textbook rules showed timing skill on the ten coins in 2020 and 2021. On 30 other coins it was 14% and 16%, against 10% by luck. The 4h channel cluster that passes on the ten coins shows no timing skill there (p from 0.12 to 0.77). The rules still cut the falling year (the frozen layered list ended 2022 at 0.81 where holding ended at 0.27), but by being out of the market, not by timing.
9. **On those coins the family with timing skill is mean reversion, and it cannot be traded as it stands.** 47%, 56% and 24% of mean-reversion rules showed skill there in the three years, and most still lost money to costs. One rule kept its timing skill on both coin sets in all three years: buy a short pullback inside an uptrend (`rsi2_pullback`) at 1h and 2h. It is in the market 6% to 9% of the time, made about 1.2 to 1.3 in 2020 and 1.4 to 1.8 in 2021, and still lost a little in 2022, ending it at 0.82 to 0.96.
10. **In a collapse, trend rules get out and mean reversion does not.** On LUNA to its halt in May 2022, holding lost everything. The median trend rule kept about 95% of its stake on that coin. The median mean-reversion rule lost all of it.

**What this adds up to.** No list has positive expectancy, long-only, in the falling year. A few single strategies ended 2022 at or above 1.00 (three frozen 4h channel settings at 1.00 to 1.04, 18 of the 180 layered strategies, and the ranking composite at 1.08). Most of them are the 4h channel cluster, which shows no timing skill on 30 other coins, so they are not evidence of an edge in a falling market. The rules do three things that held up in more than one test: they take part of a rising market with a fraction of holding's falls, they are out of a coin before it collapses, and a slow switch can keep them in cash through a bear market at a known price. Timing skill beyond that is thin: it is real on the ten largest coins in rising years, at the luck rate on other coins, and absent everywhere in 2022.


## Expectancy: what one round trip earned

A round trip is one buy and the sell that closes it, after both costs (0.12% a side). *Expectancy* is the mean result of a round trip. *Win rate* is the share that made money, and *payoff* is the mean winner divided by the size of the mean loser. A rule has positive expectancy when win rate x mean winner is larger than loss rate x mean loser.

Round trips are pooled over the ten coins and over every strategy of a list. They are far from independent: the rules of a list enter the same moves and the coins move together. So the tables describe; they do not test.

### Every textbook rule (the population)

Expectancy in basis points per round trip (100 = 1%).

| Timeframe | 2020 win rate | 2020 payoff | 2020 expectancy | 2021 win rate | 2021 payoff | 2021 expectancy | 2022 win rate | 2022 payoff | 2022 expectancy | Bars held (2020) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 21% | 1.8 | -23 | 25% | 1.9 | -20 | 20% | 1.7 | -26 | 13 |
| 15m | 26% | 2.0 | -20 | 29% | 2.1 | -11 | 25% | 1.7 | -28 | 13 |
| 30m | 29% | 2.1 | -12 | 32% | 2.3 | +8 | 27% | 1.7 | -32 | 14 |
| 1h | 32% | 2.4 | +12 | 34% | 2.6 | +49 | 29% | 1.7 | -35 | 14 |
| 2h | 35% | 2.7 | +56 | 36% | 3.0 | +133 | 30% | 1.6 | -48 | 15 |
| 4h | 38% | 3.5 | +197 | 38% | 3.8 | +312 | 31% | 1.6 | -65 | 15 |

### The 56 frozen settings

Expectancy in basis points per round trip (100 = 1%). Chosen on 2020 and 2021; the other years are out of sample for it.

| Timeframe | 2020 win rate | 2020 payoff | 2020 expectancy | 2021 win rate | 2021 payoff | 2021 expectancy | 2022 win rate | 2022 payoff | 2022 expectancy | Bars held (2020) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 29% | 2.7 | +8 | 32% | 2.9 | +54 | 26% | 2.0 | -32 | 140 |
| 15m | 32% | 3.2 | +63 | 34% | 3.3 | +128 | 27% | 2.0 | -39 | 106 |
| 30m | 33% | 2.9 | +55 | 34% | 3.0 | +104 | 29% | 1.9 | -32 | 44 |
| 1h | 39% | 2.2 | +46 | 40% | 2.4 | +98 | 33% | 1.6 | -34 | 19 |
| 2h | 43% | 2.0 | +71 | 45% | 2.4 | +162 | 36% | 1.3 | -42 | 14 |
| 4h | 35% | 3.4 | +116 | 36% | 4.0 | +250 | 30% | 1.8 | -38 | 9 |

### The 180 frozen layered strategies

Expectancy in basis points per round trip (100 = 1%). Chosen on 2020 and 2021; the other years are out of sample for it.

| Timeframe | 2020 win rate | 2020 payoff | 2020 expectancy | 2021 win rate | 2021 payoff | 2021 expectancy | 2022 win rate | 2022 payoff | 2022 expectancy | Bars held (2020) |
|---|---|---|---|---|---|---|---|---|---|---|
| 15m | 27% | 3.6 | +37 | 29% | 3.8 | +92 | 24% | 2.4 | -36 | 80 |
| 30m | 28% | 3.5 | +40 | 30% | 3.8 | +102 | 26% | 2.3 | -27 | 36 |
| 1h | 40% | 2.2 | +55 | 40% | 2.5 | +117 | 34% | 1.5 | -33 | 21 |
| 2h | 40% | 2.1 | +52 | 43% | 2.7 | +165 | 34% | 1.4 | -40 | 10 |
| 4h | 35% | 3.4 | +111 | 37% | 4.2 | +281 | 31% | 1.9 | -27 | 8 |

### The 52 frozen ranking rules

Expectancy in basis points per round trip (100 = 1%). Chosen on 2020 and 2021; the other years are out of sample for it.

| Timeframe | 2020 win rate | 2020 payoff | 2020 expectancy | 2021 win rate | 2021 payoff | 2021 expectancy | 2022 win rate | 2022 payoff | 2022 expectancy | Bars held (2020) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 21% | 4.8 | +16 | 25% | 4.1 | +30 | 18% | 1.9 | -35 | 127 |
| 15m | 26% | 4.1 | +33 | 31% | 3.6 | +62 | 24% | 1.7 | -38 | 63 |
| 30m | 30% | 3.3 | +34 | 34% | 3.3 | +83 | 28% | 1.6 | -36 | 36 |
| 1h | 34% | 2.7 | +39 | 38% | 3.0 | +116 | 32% | 1.4 | -36 | 21 |
| 2h | 37% | 2.4 | +49 | 41% | 2.7 | +136 | 34% | 1.4 | -38 | 12 |
| 4h | 41% | 2.3 | +92 | 43% | 2.7 | +211 | 37% | 1.3 | -43 | 9 |

### By the state of the market when the trade was decided

Each trade is tagged with four states, read from daily bars as of the close that decided the entry, and fixed before the run (`config/static_expectancy_v1.yaml`). Expectancy in basis points per round trip, with the number of round trips in brackets. The 180 frozen layered strategies, 1h to 4h pooled, then 5m to 30m.

**1h to 4h**

| State | Value at entry | 2020 | 2021 | 2022 |
|---|---|---|---|---|
| The coin against its own 200-day average | up | +85 (67,020) | +171 (97,088) | -73 (7,512) |
| The coin against its own 200-day average | down | +60 (21,499) | +67 (20,218) | -31 (74,221) |
| The coin against its own 200-day average | unknown | -122 (5,656) | +563 (7,435) | - |
| BTC against its 200-day average | up | +63 (79,595) | +207 (99,835) | - |
| BTC against its 200-day average | down | +86 (14,580) | +63 (24,906) | -35 (81,733) |
| Share of the ten coins above their 200-day average | broad | +65 (80,734) | +183 (118,572) | -216 (2,477) |
| Share of the ten coins above their 200-day average | narrow | +76 (13,441) | +73 (6,169) | -29 (79,256) |
| The coin's 30-day volatility, against last year's terciles | low | +96 (30,175) | +19 (9,059) | -25 (58,323) |
| The coin's 30-day volatility, against last year's terciles | mid | +72 (22,586) | +60 (25,277) | -69 (16,472) |
| The coin's 30-day volatility, against last year's terciles | high | +53 (24,992) | +204 (62,049) | -34 (6,938) |
| The coin's 30-day volatility, against last year's terciles | unknown | +25 (16,422) | +277 (28,356) | - |

**5m to 30m**

| State | Value at entry | 2020 | 2021 | 2022 |
|---|---|---|---|---|
| The coin against its own 200-day average | up | +54 (40,060) | +108 (50,883) | -63 (4,644) |
| The coin against its own 200-day average | down | +39 (17,538) | +3 (14,854) | -27 (54,314) |
| The coin against its own 200-day average | unknown | -77 (5,092) | +362 (3,512) | - |
| BTC against its 200-day average | up | +33 (50,756) | +127 (51,217) | - |
| BTC against its 200-day average | down | +64 (11,934) | +18 (18,032) | -30 (58,958) |
| Share of the ten coins above their 200-day average | broad | +35 (51,421) | +102 (63,594) | -177 (1,324) |
| Share of the ten coins above their 200-day average | narrow | +56 (11,269) | +59 (5,655) | -27 (57,634) |
| The coin's 30-day volatility, against last year's terciles | low | +59 (18,029) | -17 (4,906) | -22 (39,898) |
| The coin's 30-day volatility, against last year's terciles | mid | +47 (14,090) | +41 (13,735) | -56 (13,689) |
| The coin's 30-day volatility, against last year's terciles | high | +37 (17,473) | +112 (36,659) | -25 (5,371) |
| The coin's 30-day volatility, against last year's terciles | unknown | +5 (13,098) | +161 (13,949) | - |

### Cash is part of the result

A long-or-cash rule spends much of a falling year in cash. Every wealth figure in this tree counts cash at 0%. As a disclosure only, at an assumed 4% a year on idle stablecoins, the median textbook rule of each timeframe would have added this much over the scored part of 2022. No result or mark uses it.

| Timeframe | Median time in the market, 2022 | Time in cash | Added by 4% on cash |
|---|---|---|---|
| 5m | 48% | 52% | +2.0% |
| 15m | 47% | 53% | +2.1% |
| 30m | 46% | 54% | +2.1% |
| 1h | 44% | 56% | +2.2% |
| 2h | 41% | 59% | +2.3% |
| 4h | 37% | 63% | +2.4% |

## A consensus of rules: one position from many

Many rules on one coin enter and leave the same moves a few bars apart, each paying its own costs. A consensus holds one position: it turns on when the share of its member rules that are long reaches the *enter* level and off when the share falls below the *exit* level. With the two levels apart it has a band, so it does not flip when the share hovers. A set is every textbook setting of whole rule families; no member is picked. Declared in `config/static_vote_v1.yaml` before the code ran.

### Round trips and results against the members

Medians over the six sets (five trend sets and mean reversion), per timeframe and band. *Round trips* is the consensus's count as a share of its median member's. *Beats* counts the sets, out of six, whose consensus ended the year above its median member.

| Timeframe | Enter / exit | Round trips vs median member | Consensus 2020 | Median member 2020 | Beats 2020 | Consensus 2021 | Median member 2021 | Beats 2021 | Consensus 2022 | Median member 2022 | Beats 2022 | Above the upper-quartile member, 2022 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 0.5 / 0.5 | 112% | 0.00 | 0.01 | 0 of 6 | 0.00 | 0.02 | 1 of 6 | 0.00 | 0.00 | 1 of 6 | 0 of 6 |
| 5m | 0.6 / 0.4 | 66% | 0.03 | 0.01 | 6 of 6 | 0.07 | 0.02 | 6 of 6 | 0.02 | 0.00 | 6 of 6 | 2 of 6 |
| 5m | 0.7 / 0.3 | 44% | 0.07 | 0.01 | 6 of 6 | 0.14 | 0.02 | 6 of 6 | 0.05 | 0.00 | 6 of 6 | 6 of 6 |
| 5m | 0.8 / 0.2 | 30% | 0.25 | 0.01 | 6 of 6 | 0.44 | 0.02 | 6 of 6 | 0.13 | 0.00 | 6 of 6 | 6 of 6 |
| 15m | 0.5 / 0.5 | 111% | 0.10 | 0.22 | 1 of 6 | 0.19 | 0.29 | 1 of 6 | 0.08 | 0.11 | 0 of 6 | 0 of 6 |
| 15m | 0.6 / 0.4 | 65% | 0.38 | 0.22 | 6 of 6 | 0.77 | 0.29 | 6 of 6 | 0.22 | 0.11 | 6 of 6 | 2 of 6 |
| 15m | 0.7 / 0.3 | 42% | 0.56 | 0.22 | 6 of 6 | 1.31 | 0.29 | 6 of 6 | 0.27 | 0.11 | 6 of 6 | 6 of 6 |
| 15m | 0.8 / 0.2 | 29% | 0.92 | 0.22 | 6 of 6 | 2.06 | 0.29 | 6 of 6 | 0.41 | 0.11 | 6 of 6 | 6 of 6 |
| 30m | 0.5 / 0.5 | 114% | 0.43 | 0.66 | 2 of 6 | 1.24 | 1.34 | 3 of 6 | 0.22 | 0.31 | 0 of 6 | 0 of 6 |
| 30m | 0.6 / 0.4 | 64% | 0.90 | 0.66 | 6 of 6 | 1.71 | 1.34 | 6 of 6 | 0.36 | 0.31 | 6 of 6 | 1 of 6 |
| 30m | 0.7 / 0.3 | 43% | 1.05 | 0.66 | 5 of 6 | 2.85 | 1.34 | 6 of 6 | 0.46 | 0.31 | 6 of 6 | 5 of 6 |
| 30m | 0.8 / 0.2 | 30% | 1.48 | 0.66 | 6 of 6 | 4.30 | 1.34 | 6 of 6 | 0.55 | 0.31 | 6 of 6 | 6 of 6 |
| 1h | 0.5 / 0.5 | 111% | 0.98 | 1.20 | 1 of 6 | 2.22 | 2.44 | 2 of 6 | 0.42 | 0.46 | 1 of 6 | 0 of 6 |
| 1h | 0.6 / 0.4 | 63% | 1.54 | 1.20 | 6 of 6 | 3.28 | 2.44 | 5 of 6 | 0.60 | 0.46 | 6 of 6 | 4 of 6 |
| 1h | 0.7 / 0.3 | 44% | 1.91 | 1.20 | 6 of 6 | 4.30 | 2.44 | 6 of 6 | 0.64 | 0.46 | 6 of 6 | 4 of 6 |
| 1h | 0.8 / 0.2 | 31% | 2.85 | 1.20 | 6 of 6 | 4.36 | 2.44 | 6 of 6 | 0.68 | 0.46 | 6 of 6 | 6 of 6 |
| 2h | 0.5 / 0.5 | 116% | 1.71 | 1.63 | 3 of 6 | 3.60 | 3.23 | 6 of 6 | 0.58 | 0.60 | 2 of 6 | 0 of 6 |
| 2h | 0.6 / 0.4 | 63% | 2.33 | 1.63 | 5 of 6 | 4.38 | 3.23 | 5 of 6 | 0.68 | 0.60 | 6 of 6 | 2 of 6 |
| 2h | 0.7 / 0.3 | 46% | 2.53 | 1.63 | 4 of 6 | 4.98 | 3.23 | 5 of 6 | 0.71 | 0.60 | 6 of 6 | 5 of 6 |
| 2h | 0.8 / 0.2 | 31% | 2.44 | 1.63 | 5 of 6 | 6.48 | 3.23 | 5 of 6 | 0.72 | 0.60 | 6 of 6 | 6 of 6 |
| 4h | 0.5 / 0.5 | 106% | 2.16 | 2.43 | 1 of 6 | 5.39 | 4.21 | 6 of 6 | 0.69 | 0.65 | 5 of 6 | 2 of 6 |
| 4h | 0.6 / 0.4 | 62% | 2.35 | 2.43 | 2 of 6 | 6.55 | 4.21 | 6 of 6 | 0.71 | 0.65 | 6 of 6 | 4 of 6 |
| 4h | 0.7 / 0.3 | 45% | 2.30 | 2.43 | 2 of 6 | 6.28 | 4.21 | 6 of 6 | 0.70 | 0.65 | 4 of 6 | 3 of 6 |
| 4h | 0.8 / 0.2 | 33% | 2.30 | 2.43 | 2 of 6 | 6.98 | 4.21 | 6 of 6 | 0.72 | 0.65 | 3 of 6 | 2 of 6 |

### The control: a consensus of coin flips

Twenty coin-flip rules vote under the same four bands. It has no information, only the band's long holds. Wealth by year, beside the consensus of all four trend families.

| Timeframe | Enter / exit | Coin flips: wealth 20 / 21 / 22 | Trend rules: wealth 20 / 21 / 22 | Coin flips: p 20 / 21 / 22 | Trend rules: p 20 / 21 / 22 |
|---|---|---|---|---|---|
| 5m | 0.5 / 0.5 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.56 / 0.90 / 0.24 | 1.00 / 0.88 / 0.92 |
| 5m | 0.6 / 0.4 | 0.13 / 0.47 / 0.03 | 0.02 / 0.05 / 0.01 | 0.74 / 0.26 / 0.87 | 1.00 / 0.84 / 0.86 |
| 5m | 0.7 / 0.3 | 0.76 / 2.31 / 0.15 | 0.07 / 0.14 / 0.04 | 0.96 / 0.89 / 0.97 | 0.98 / 0.91 / 0.84 |
| 5m | 0.8 / 0.2 | 1.55 / 8.81 / 0.33 | 0.26 / 0.45 / 0.10 | 0.97 / 0.38 / 0.76 | 0.91 / 0.79 / 0.81 |
| 15m | 0.5 / 0.5 | 0.02 / 0.08 / 0.01 | 0.06 / 0.14 / 0.04 | 0.69 / 0.27 / 0.80 | 0.96 / 0.83 / 0.68 |
| 15m | 0.6 / 0.4 | 0.84 / 1.28 / 0.22 | 0.39 / 0.88 / 0.19 | 0.72 / 0.88 / 0.37 | 0.85 / 0.57 / 0.58 |
| 15m | 0.7 / 0.3 | 2.44 / 8.30 / 0.42 | 0.60 / 1.72 / 0.24 | 0.29 / 0.11 / 0.28 | 0.83 / 0.30 / 0.76 |
| 15m | 0.8 / 0.2 | 1.20 / 5.59 / 0.39 | 1.07 / 4.07 / 0.39 | 0.97 / 0.73 / 0.36 | 0.57 / 0.02 / 0.57 |
| 30m | 0.5 / 0.5 | 0.25 / 0.47 / 0.06 | 0.36 / 1.12 / 0.17 | 0.50 / 0.68 / 0.60 | 0.79 / 0.24 / 0.61 |
| 30m | 0.6 / 0.4 | 1.49 / 2.99 / 0.29 | 1.02 / 3.27 / 0.32 | 0.56 / 0.58 / 0.63 | 0.48 / 0.06 / 0.69 |
| 30m | 0.7 / 0.3 | 2.31 / 3.06 / 0.46 | 1.54 / 4.79 / 0.45 | 0.55 / 0.79 / 0.32 | 0.23 / 0.02 / 0.55 |
| 30m | 0.8 / 0.2 | 4.11 / 4.26 / 0.34 | 2.02 / 5.06 / 0.52 | 0.07 / 0.70 / 0.74 | 0.13 / 0.04 / 0.62 |
| 1h | 0.5 / 0.5 | 0.69 / 1.23 / 0.28 | 1.13 / 2.90 / 0.36 | 0.54 / 0.67 / 0.07 | 0.25 / 0.09 / 0.54 |
| 1h | 0.6 / 0.4 | 1.95 / 7.60 / 0.58 | 2.15 / 4.82 / 0.57 | 0.53 / 0.04 / 0.07 | 0.09 / 0.05 / 0.40 |
| 1h | 0.7 / 0.3 | 2.64 / 6.56 / 0.29 | 2.77 / 5.13 / 0.68 | 0.48 / 0.35 / 0.89 | 0.04 / 0.07 / 0.35 |
| 1h | 0.8 / 0.2 | 2.16 / 2.63 / 0.28 | 3.43 / 6.19 / 0.70 | 0.54 / 0.81 / 1.00 | 0.03 / 0.05 / 0.42 |
| 2h | 0.5 / 0.5 | 2.98 / 1.08 / 0.51 | 1.91 / 4.12 / 0.55 | 0.04 / 0.98 / 0.05 | 0.07 / 0.07 / 0.48 |
| 2h | 0.6 / 0.4 | 2.76 / 9.79 / 0.52 | 2.50 / 6.58 / 0.69 | 0.34 / 0.05 / 0.28 | 0.05 / 0.02 / 0.42 |
| 2h | 0.7 / 0.3 | 3.89 / 5.24 / 0.43 | 2.44 / 6.85 / 0.79 | 0.23 / 0.46 / 0.80 | 0.09 / 0.02 / 0.31 |
| 2h | 0.8 / 0.2 | 2.17 / 11.62 / 0.56 | 2.42 / 6.68 / 0.73 | 0.21 / 0.06 / 0.84 | 0.12 / 0.03 / 0.48 |
| 4h | 0.5 / 0.5 | 1.42 / 7.85 / 0.55 | 2.15 / 7.25 / 0.77 | 0.72 / 0.08 / 0.17 | 0.07 / 0.02 / 0.31 |
| 4h | 0.6 / 0.4 | 1.27 / 7.11 / 0.44 | 1.99 / 7.09 / 0.77 | 0.94 / 0.39 / 0.64 | 0.13 / 0.03 / 0.41 |
| 4h | 0.7 / 0.3 | 2.46 / 13.52 / 0.63 | 1.97 / 8.25 / 0.76 | 0.78 / 0.05 / 0.31 | 0.15 / 0.02 / 0.44 |
| 4h | 0.8 / 0.2 | 2.14 / 4.85 / 0.40 | 2.30 / 8.86 / 0.79 | 0.22 / 0.00 / 0.86 | 0.05 / 0.04 / 0.42 |

### The three-year freeze rule, and who passes it

The rule was fixed with the pipeline session before any run. *Robust*: book wealth above 1.0 in at least two of the three years, and in 2022 a result before costs above what holding made for the same time in the market. *Skill*: the three yearly shift-test p-values combined (Fisher) at most 0.01, and the 2022 p-value on its own at most 0.20, so two rising years cannot carry it. The controls go through the same rule.

| Group | Specs | Robust | Skill | Pass both | Skill passes expected by luck, at most |
|---|---|---|---|---|---|
| Consensus specs | 144 | 48 | 10 | 2 | 1.4 |
| Control: coin-flip consensus | 24 | 8 | 0 | 0 | 0.2 |
| Bare member rules, six timeframes | 468 | 159 | 30 | 13 | 4.7 |
| Control: weekday rule and one coin flip | 12 | 6 | 0 | 0 | 0.1 |

Consensus specs that pass:

| Strategy | Wealth 2020 | 2021 | 2022 | Worst fall 2022 | Holding 2022 | Timing can afford 2022 (bp a side) | p 2020 | p 2021 | p 2022 | Round trips, three years |
|---|---|---|---|---|---|---|---|---|---|---|
| `vote(0.6,0.4)|time_4h|of[14:6c3dbc]` | 2.20 | 4.55 | 0.97 | -23% | 0.30 | +46.2 | 0.033 | 0.002 | 0.189 | 750 |
| `vote(0.7,0.3)|time_4h|of[14:6c3dbc]` | 2.21 | 4.71 | 1.02 | -20% | 0.30 | +58.5 | 0.029 | 0.002 | 0.155 | 625 |

Bare rules that pass (the same rule applied to the members of the vote run):

| Strategy | Wealth 2020 | 2021 | 2022 | Worst fall 2022 | Holding 2022 | Timing can afford 2022 (bp a side) | p 2020 | p 2021 | p 2022 | Round trips, three years |
|---|---|---|---|---|---|---|---|---|---|---|
| `hma_cross(21,55)|time_1h` | 3.63 | 8.26 | 0.45 | -56% | 0.30 | +6.7 | 0.001 | 0.001 | 0.180 | 6626 |
| `zlema_cross(21,55)|time_1h` | 3.01 | 5.38 | 0.53 | -51% | 0.30 | +10.2 | 0.004 | 0.029 | 0.177 | 5498 |
| `range_expansion(20,1.5)|time_1h` | 1.51 | 2.63 | 0.86 | -27% | 0.30 | +12.4 | 0.041 | 0.007 | 0.139 | 2656 |
| `rsi2_pullback(200,2,10,5)|time_1h` | 1.24 | 1.44 | 0.82 | -22% | 0.30 | +7.4 | 0.000 | 0.001 | 0.072 | 5095 |
| `cvd_trend(50)|time_1h` | 1.71 | 3.59 | 0.55 | -49% | 0.30 | +5.2 | 0.003 | 0.097 | 0.157 | 5190 |
| `rsi2_pullback(200,2,10,5)|time_2h` | 1.20 | 1.38 | 0.92 | -12% | 0.30 | +10.1 | 0.018 | 0.071 | 0.159 | 2529 |
| `ibs_revert(0.2,0.8)|time_2h` | 1.06 | 2.37 | 0.27 | -74% | 0.30 | +3.3 | 0.039 | 0.019 | 0.102 | 12304 |
| `cvd_trend(50)|time_2h` | 2.04 | 4.82 | 0.77 | -37% | 0.30 | +17.1 | 0.002 | 0.033 | 0.108 | 2393 |
| `dema_cross(21,55)|time_30m` | 2.28 | 4.57 | 0.47 | -59% | 0.30 | +8.2 | 0.010 | 0.031 | 0.153 | 7523 |
| `linreg_slope(50)|time_30m` | 3.54 | 4.75 | 0.70 | -48% | 0.30 | +16.4 | 0.001 | 0.123 | 0.081 | 5001 |
| `atr_channel(20,2)|time_4h` | 2.27 | 3.35 | 1.00 | -26% | 0.30 | +54.9 | 0.030 | 0.019 | 0.177 | 773 |
| `keltner(20,2)|time_4h` | 2.26 | 3.98 | 1.04 | -17% | 0.30 | +66.7 | 0.016 | 0.001 | 0.148 | 615 |
| `range_expansion(20,1.5)|time_4h` | 2.46 | 3.81 | 1.03 | -18% | 0.30 | +52.6 | 0.002 | 0.001 | 0.109 | 689 |

## A slow rule on a fast clock

In the second pass a rule's lookback shrank with its timeframe: SMA(10, 50) looks back four hours on 5m bars and eight days on 4h bars. Here the lookback is held equal in clock time and only the decision clock changes: the 4h rule SMA(10, 50) becomes SMA(160, 800) on 15m bars. The fast-clock rule can act up to one slow bar sooner, and it can also flip back and forth around its threshold. The *twin* cannot leave within one slow bar of entering nor re-enter within one slow bar of leaving, so what it keeps is the earlier action without the churn. Declared in `config/static_clock_v1.yaml`.

Each fast-clock cell is paired with the slow-clock textbook cell of the same setting. Medians over the rules whose fast-clock form is the same rule (average crosses, rate of change, channels and the like). *Change in wealth* is the log of fast over slow, after costs; +0.10 is about 10% more.

| Slow clock | Fast clock | Lengths | Form | Rules | Round trips, fast over slow (20 / 21 / 22) | Change in wealth (20 / 21 / 22) | Rules better on the fast clock (20 / 21 / 22) | Change in what timing can afford, bp a side (20 / 21 / 22) | Faster clock pays |
|---|---|---|---|---|---|---|---|---|---|
| 1h | 5m | x12 | bare | 55 | 1.2 / 1.2 / 1.3 | -0.04 / -0.01 / -0.05 | 42% / 47% / 27% | -0.9 / -1.5 / -0.7 | no |
| 1h | 5m | x12 | twin | 55 | 1.2 / 1.1 / 1.1 | -0.04 / -0.01 / -0.04 | 45% / 47% / 27% | -0.7 / -1.5 / -0.8 | no |
| 1h | 15m | x4 | bare | 55 | 1.2 / 1.1 / 1.2 | -0.07 / -0.02 / -0.07 | 35% / 44% / 31% | -1.1 / -1.6 / -0.3 | no |
| 1h | 15m | x4 | twin | 55 | 1.1 / 1.1 / 1.1 | -0.06 / -0.02 / -0.08 | 35% / 47% / 29% | -1.2 / -1.6 / -0.4 | no |
| 1h | 30m | x2 | bare | 55 | 1.1 / 1.1 / 1.1 | -0.05 / -0.04 / -0.04 | 29% / 45% / 27% | -1.0 / -1.0 / -0.6 | no |
| 1h | 30m | x2 | twin | 55 | 1.0 / 1.0 / 1.0 | -0.03 / -0.03 / -0.03 | 33% / 47% / 29% | -0.9 / -0.9 / -0.5 | no |
| 2h | 5m | x24 | bare | 55 | 1.2 / 1.3 / 1.2 | +0.02 / -0.02 / -0.08 | 56% / 49% / 22% | -1.5 / -5.5 / -1.5 | no |
| 2h | 5m | x24 | twin | 55 | 1.2 / 1.2 / 1.1 | +0.03 / -0.01 / -0.05 | 58% / 49% / 25% | -1.3 / -5.4 / -0.6 | no |
| 2h | 15m | x8 | bare | 55 | 1.1 / 1.2 / 1.2 | +0.01 / -0.03 / -0.07 | 53% / 45% / 22% | -1.9 / -4.8 / -1.4 | no |
| 2h | 15m | x8 | twin | 55 | 1.1 / 1.2 / 1.1 | +0.02 / -0.02 / -0.04 | 55% / 47% / 31% | -1.6 / -5.5 / -0.3 | no |
| 2h | 30m | x4 | bare | 55 | 1.1 / 1.2 / 1.1 | +0.01 / -0.02 / -0.07 | 53% / 45% / 24% | -1.5 / -3.5 / -0.2 | no |
| 2h | 30m | x4 | twin | 55 | 1.1 / 1.2 / 1.1 | +0.01 / -0.01 / -0.03 | 55% / 47% / 27% | -1.5 / -3.3 / -0.7 | no |
| 2h | 1h | x2 | bare | 55 | 1.0 / 1.1 / 1.1 | +0.00 / -0.04 / -0.02 | 51% / 27% / 35% | -0.5 / -3.2 / +0.3 | no |
| 2h | 1h | x2 | twin | 55 | 1.0 / 1.1 / 1.1 | +0.00 / -0.02 / -0.02 | 53% / 36% / 35% | -0.3 / -3.3 / -0.5 | no |
| 4h | 5m | x48 | bare | 55 | 1.2 / 1.2 / 1.3 | +0.02 / +0.01 / -0.03 | 51% / 51% / 42% | -12.8 / -10.8 / -4.4 | no |
| 4h | 5m | x48 | twin | 55 | 1.1 / 1.2 / 1.1 | +0.02 / +0.01 / -0.01 | 55% / 51% / 42% | -10.2 / -10.3 / -3.6 | no |
| 4h | 15m | x16 | bare | 55 | 1.2 / 1.2 / 1.2 | +0.00 / +0.00 / -0.02 | 51% / 51% / 36% | -13.1 / -11.9 / -3.4 | no |
| 4h | 15m | x16 | twin | 55 | 1.2 / 1.2 / 1.2 | +0.01 / +0.01 / -0.01 | 55% / 51% / 36% | -9.8 / -11.5 / -2.4 | no |
| 4h | 30m | x8 | bare | 55 | 1.1 / 1.1 / 1.1 | +0.00 / -0.01 / -0.02 | 51% / 47% / 42% | -11.9 / -8.0 / -2.5 | no |
| 4h | 30m | x8 | twin | 55 | 1.1 / 1.1 / 1.1 | +0.00 / +0.00 / -0.01 | 55% / 51% / 36% | -10.2 / -6.4 / -2.4 | no |
| 4h | 1h | x4 | bare | 55 | 1.1 / 1.1 / 1.1 | -0.01 / -0.01 / -0.02 | 47% / 44% / 35% | -9.3 / -5.5 / -2.1 | no |
| 4h | 1h | x4 | twin | 55 | 1.1 / 1.1 / 1.1 | -0.00 / -0.00 / -0.01 | 49% / 45% / 42% | -6.6 / -6.3 / -2.8 | no |
| 4h | 2h | x2 | bare | 55 | 1.1 / 1.1 / 1.0 | -0.01 / -0.00 / -0.01 | 47% / 49% / 35% | -6.6 / -1.3 / -2.8 | no |
| 4h | 2h | x2 | twin | 55 | 1.0 / 1.0 / 1.0 | -0.01 / +0.01 / -0.01 | 47% / 55% / 38% | -5.3 / -1.9 / -2.3 | no |

### Rules measured against one bar's range (reported apart)

| Slow clock | Fast clock | Lengths | Form | Rules | Round trips, fast over slow (20 / 21 / 22) | Change in wealth (20 / 21 / 22) | Rules better on the fast clock (20 / 21 / 22) | Change in what timing can afford, bp a side (20 / 21 / 22) | Faster clock pays |
|---|---|---|---|---|---|---|---|---|---|
| 1h | 5m | x12 | bare | 13 | 4.0 / 3.9 / 4.2 | -1.55 / -1.78 / -1.47 | 8% / 23% / 8% | -5.3 / -9.2 / -0.7 | no |
| 1h | 5m | x12 | twin | 13 | 3.9 / 3.5 / 4.0 | -0.78 / -0.63 / -0.73 | 8% / 15% / 8% | -4.8 / -7.6 / -0.6 | no |
| 1h | 15m | x4 | bare | 13 | 2.2 / 2.2 / 2.2 | -0.77 / -0.68 / -0.85 | 8% / 23% / 8% | -5.0 / -6.2 / -0.6 | no |
| 1h | 15m | x4 | twin | 13 | 2.1 / 2.0 / 2.2 | -0.51 / -0.45 / -0.53 | 15% / 23% / 8% | -3.5 / -6.2 / -1.1 | no |
| 1h | 30m | x2 | bare | 13 | 1.5 / 1.5 / 1.5 | -0.33 / -0.40 / -0.54 | 15% / 31% / 15% | -2.7 / -5.1 / -1.5 | no |
| 1h | 30m | x2 | twin | 13 | 1.5 / 1.4 / 1.5 | -0.34 / -0.22 / -0.37 | 15% / 31% / 15% | -2.2 / -5.0 / -0.8 | no |
| 2h | 5m | x24 | bare | 13 | 5.5 / 5.5 / 6.0 | -1.15 / -1.47 / -0.94 | 15% / 0% / 15% | -12.9 / -20.9 / -0.8 | no |
| 2h | 5m | x24 | twin | 13 | 4.6 / 4.2 / 4.5 | -0.69 / -0.54 / -0.61 | 15% / 8% / 15% | -10.6 / -17.5 / -1.4 | no |
| 2h | 15m | x8 | bare | 13 | 3.0 / 3.1 / 3.2 | -0.57 / -0.77 / -0.52 | 15% / 23% / 15% | -12.7 / -20.2 / +0.4 | no |
| 2h | 15m | x8 | twin | 13 | 2.7 / 2.8 / 3.0 | -0.46 / -0.39 / -0.35 | 15% / 31% / 15% | -11.3 / -16.9 / -1.7 | no |
| 2h | 30m | x4 | bare | 13 | 2.0 / 2.2 / 2.2 | -0.30 / -0.64 / -0.29 | 23% / 23% / 15% | -10.3 / -18.4 / +0.6 | no |
| 2h | 30m | x4 | twin | 13 | 1.9 / 1.9 / 2.2 | -0.21 / -0.29 / -0.29 | 23% / 23% / 15% | -9.0 / -16.4 / -0.2 | no |
| 2h | 1h | x2 | bare | 13 | 1.5 / 1.5 / 1.5 | -0.15 / -0.17 / -0.12 | 23% / 31% / 23% | -4.5 / -10.5 / +2.1 | no |
| 2h | 1h | x2 | twin | 13 | 1.4 / 1.4 / 1.4 | -0.09 / -0.16 / -0.09 | 23% / 31% / 23% | -3.2 / -8.2 / +2.5 | no |
| 4h | 5m | x48 | bare | 13 | 7.5 / 7.3 / 8.8 | -1.16 / -0.98 / -0.71 | 8% / 23% / 8% | -21.3 / -48.0 / -2.6 | no |
| 4h | 5m | x48 | twin | 13 | 5.1 / 4.4 / 4.9 | -0.13 / -0.16 / -0.53 | 15% / 31% / 15% | -21.5 / -31.6 / -2.8 | no |
| 4h | 15m | x16 | bare | 13 | 4.1 / 4.2 / 4.7 | -0.66 / -0.53 / -0.45 | 23% / 31% / 15% | -23.4 / -44.0 / -2.2 | no |
| 4h | 15m | x16 | twin | 13 | 3.2 / 3.8 / 3.9 | -0.17 / -0.09 / -0.31 | 15% / 38% / 23% | -22.1 / -29.1 / -1.5 | no |
| 4h | 30m | x8 | bare | 13 | 2.9 / 2.9 / 3.2 | -0.40 / -0.23 / -0.38 | 23% / 38% / 15% | -24.6 / -36.4 / -3.1 | no |
| 4h | 30m | x8 | twin | 13 | 2.4 / 2.8 / 2.8 | -0.18 / -0.08 / -0.31 | 23% / 46% / 23% | -24.6 / -22.9 / -3.0 | no |
| 4h | 1h | x4 | bare | 13 | 2.0 / 2.1 / 2.2 | -0.27 / -0.16 / -0.29 | 23% / 38% / 23% | -11.9 / -13.5 / -2.4 | no |
| 4h | 1h | x4 | twin | 13 | 1.7 / 2.1 / 2.0 | -0.13 / -0.04 / -0.16 | 23% / 46% / 23% | -20.1 / -12.9 / -2.4 | no |
| 4h | 2h | x2 | bare | 13 | 1.5 / 1.5 / 1.5 | -0.05 / -0.05 / -0.11 | 46% / 38% / 31% | -8.7 / -8.5 / -0.2 | no |
| 4h | 2h | x2 | twin | 13 | 1.4 / 1.4 / 1.4 | -0.05 / -0.02 / -0.06 | 38% / 46% / 38% | -9.1 / -5.4 / -0.3 | no |

### Oscillators with fixed levels (reported apart)

| Slow clock | Fast clock | Lengths | Form | Rules | Round trips, fast over slow (20 / 21 / 22) | Change in wealth (20 / 21 / 22) | Rules better on the fast clock (20 / 21 / 22) | Change in what timing can afford, bp a side (20 / 21 / 22) | Faster clock pays |
|---|---|---|---|---|---|---|---|---|---|
| 1h | 5m | x12 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.32 / -0.52 / +0.21 | 40% / 10% / 80% | -0.6 / +431.1 / +0.8 | no |
| 1h | 5m | x12 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.01 / -0.38 / +0.37 | 50% / 10% / 80% | -1.3 / +431.1 / +2.4 | no |
| 1h | 15m | x4 | bare | 10 | 0.1 / 0.1 / 0.1 | -0.25 / -0.31 / +0.14 | 40% / 20% / 60% | +0.5 / +98.1 / -0.7 | no |
| 1h | 15m | x4 | twin | 10 | 0.1 / 0.1 / 0.1 | -0.17 / -0.32 / +0.14 | 40% / 20% / 70% | -0.2 / +97.4 / -1.6 | no |
| 1h | 30m | x2 | bare | 10 | 0.5 / 0.4 / 0.5 | -0.17 / -0.21 / +0.04 | 40% / 10% / 50% | -1.3 / +4.0 / -0.1 | no |
| 1h | 30m | x2 | twin | 10 | 0.5 / 0.4 / 0.5 | -0.18 / -0.22 / +0.05 | 40% / 10% / 50% | -1.0 / +1.7 / -0.6 | no |
| 2h | 5m | x24 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.29 / -0.74 / +0.25 | 30% / 0% / 80% | -3.3 / -3.8 / +1.1 | no |
| 2h | 5m | x24 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.22 / -0.64 / +0.25 | 30% / 0% / 90% | -3.0 / -0.6 / -0.9 | no |
| 2h | 15m | x8 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.30 / -0.58 / +0.16 | 30% / 10% / 70% | -4.4 / -0.8 / +1.9 | no |
| 2h | 15m | x8 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.17 / -0.58 / +0.25 | 30% / 10% / 90% | -4.5 / -3.2 / -0.2 | no |
| 2h | 30m | x4 | bare | 10 | 0.1 / 0.1 / 0.1 | -0.30 / -0.50 / +0.15 | 30% / 10% / 70% | -2.5 / +65.4 / +9.0 | no |
| 2h | 30m | x4 | twin | 10 | 0.1 / 0.1 / 0.1 | -0.23 / -0.39 / +0.20 | 30% / 10% / 90% | +0.1 / +65.4 / +9.2 | no |
| 2h | 1h | x2 | bare | 10 | 0.5 / 0.4 / 0.5 | -0.14 / -0.26 / +0.09 | 40% / 10% / 80% | -0.3 / +6.2 / +3.6 | no |
| 2h | 1h | x2 | twin | 10 | 0.5 / 0.4 / 0.5 | -0.12 / -0.25 / +0.17 | 40% / 10% / 90% | -1.1 / +4.9 / +3.5 | no |
| 4h | 5m | x48 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.28 / -0.49 / +0.26 | 40% / 10% / 90% | -14.7 / +0.4 / -6.6 | no |
| 4h | 5m | x48 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.07 / -0.44 / +0.28 | 40% / 20% / 90% | -12.7 / +35.0 / -14.7 | no |
| 4h | 15m | x16 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.32 / -0.71 / +0.22 | 40% / 10% / 80% | -12.7 / -26.2 / -8.8 | no |
| 4h | 15m | x16 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.19 / -0.38 / +0.26 | 40% / 10% / 90% | -9.5 / -7.4 / -11.4 | no |
| 4h | 30m | x8 | bare | 10 | 0.0 / 0.0 / 0.0 | -0.25 / -0.54 / +0.22 | 40% / 10% / 70% | -3.8 / +279.1 / -4.3 | no |
| 4h | 30m | x8 | twin | 10 | 0.0 / 0.0 / 0.0 | -0.16 / -0.37 / +0.28 | 40% / 10% / 80% | +1.1 / +276.8 / -4.6 | no |
| 4h | 1h | x4 | bare | 10 | 0.2 / 0.1 / 0.1 | -0.07 / -0.58 / +0.25 | 50% / 10% / 70% | -7.6 / +142.5 / +2.3 | no |
| 4h | 1h | x4 | twin | 10 | 0.2 / 0.1 / 0.1 | +0.01 / -0.37 / +0.25 | 60% / 10% / 70% | -4.8 / +142.5 / +2.5 | no |
| 4h | 2h | x2 | bare | 10 | 0.5 / 0.4 / 0.5 | -0.04 / -0.23 / +0.14 | 50% / 20% / 80% | -10.6 / +30.4 / -5.3 | no |
| 4h | 2h | x2 | twin | 10 | 0.5 / 0.4 / 0.5 | -0.01 / -0.23 / +0.14 | 50% / 20% / 80% | -9.4 / +30.0 / -5.4 | no |

Pairs scored on the same coins in every year: 100% of 1872.

## Market-state gates on every rule

Breadth is the share of the ten coins above their own average: the cross-coin form of the one gate that kept timing value in 2022 (the coin's own 200-bar average, `self200`). Each gate is put on every textbook rule and judged as the second pass judged gates. `breadth200` reads 200 bars of the rule's own timeframe, `breadth_d50` reads 50 daily bars, and `self200_breadth` keeps `self200` real in its placebo, so its timing value is what breadth adds to `self200`. Declared in `config/static_state_v1.yaml`.

*Timing value* is the log of the gated rule's book wealth over its placebo's: the same gate path moved round by half inside each year, so the time in the market is equal and only the timing differs. Positive means the gate was open at better times than a gate open equally long at other times. Medians over the rules.

| Gate | Timeframe | Rules paired | Timing value 2020 | Beat placebo 2020 | Timing value 2021 | Beat placebo 2021 | Timing value 2022 | Beat placebo 2022 | Median wealth, rule alone (20 / 21 / 22) | Behind the gate | Behind the placebo | Timing value on buy and hold | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breadth200 | 5m | 78 | -0.02 | 50% | +0.28 | 72% | -0.01 | 46% | 0.01 / 0.01 / 0.00 | 0.00 / 0.01 / 0.00 | 0.00 / 0.01 / 0.00 | -0.01 / +0.48 / +0.22 | no |
| breadth200 | 15m | 78 | +0.00 | 50% | -0.10 | 33% | -0.21 | 22% | 0.22 / 0.46 / 0.09 | 0.22 / 0.35 / 0.12 | 0.20 / 0.44 / 0.15 | +0.13 / -0.39 / +0.12 | no |
| breadth200 | 30m | 78 | +0.25 | 86% | +0.08 | 67% | +0.24 | 85% | 0.69 / 1.40 / 0.29 | 0.65 / 1.22 / 0.44 | 0.57 / 1.12 / 0.35 | +0.53 / +0.22 / +1.10 | **helps** |
| breadth200 | 1h | 78 | -0.11 | 12% | -0.20 | 21% | +0.19 | 90% | 1.37 / 2.78 / 0.46 | 1.08 / 2.24 / 0.72 | 1.20 / 3.02 / 0.51 | -0.69 / -0.93 / +1.07 | no |
| breadth200 | 2h | 78 | -0.06 | 22% | -0.11 | 17% | +0.31 | 92% | 1.95 / 3.42 / 0.58 | 1.56 / 3.47 / 0.92 | 1.58 / 4.39 / 0.72 | -0.30 / -0.85 / +0.93 | no |
| breadth200 | 4h | 78 | +0.16 | 90% | +0.16 | 85% | +0.08 | 67% | 2.45 / 4.65 / 0.66 | 2.07 / 4.93 / 0.93 | 1.76 / 4.34 / 0.87 | +0.63 / -0.17 / +0.25 | **helps** |
| breadth_d50 | 5m | 78 | -0.02 | 46% | +0.37 | 99% | -0.20 | 21% | 0.01 / 0.01 / 0.00 | 0.05 / 0.07 / 0.20 | 0.04 / 0.05 / 0.25 | +0.07 / +0.75 / -0.15 | no |
| breadth_d50 | 15m | 78 | +0.02 | 58% | +0.33 | 95% | -0.28 | 15% | 0.22 / 0.46 / 0.09 | 0.38 / 0.81 / 0.46 | 0.39 / 0.63 / 0.59 | +0.09 / +0.75 / -0.15 | no |
| breadth_d50 | 30m | 78 | +0.03 | 63% | +0.37 | 99% | -0.19 | 26% | 0.69 / 1.40 / 0.29 | 0.72 / 1.76 / 0.61 | 0.72 / 1.40 / 0.74 | +0.09 / +0.75 / -0.15 | no |
| breadth_d50 | 1h | 78 | +0.10 | 78% | +0.41 | 96% | -0.07 | 35% | 1.37 / 2.78 / 0.46 | 1.13 / 3.43 / 0.80 | 1.05 / 2.22 / 0.80 | +0.09 / +0.75 / -0.15 | no |
| breadth_d50 | 2h | 78 | +0.10 | 73% | +0.39 | 99% | +0.03 | 53% | 1.95 / 3.42 / 0.58 | 1.51 / 4.44 / 0.83 | 1.36 / 2.64 / 0.83 | +0.09 / +0.74 / -0.14 | no |
| breadth_d50 | 4h | 78 | +0.06 | 78% | +0.41 | 97% | -0.02 | 45% | 2.45 / 4.65 / 0.66 | 1.67 / 5.77 / 0.88 | 1.54 / 3.83 / 0.89 | +0.09 / +0.74 / -0.14 | no |
| self200 | 5m | 78 | -0.20 | 26% | +0.61 | 81% | +0.01 | 53% | 0.01 / 0.01 / 0.00 | 0.01 / 0.02 / 0.01 | 0.01 / 0.02 / 0.01 | -0.71 / +0.77 / +0.35 | no |
| self200 | 15m | 78 | +0.02 | 58% | +0.23 | 81% | -0.09 | 29% | 0.22 / 0.46 / 0.09 | 0.22 / 0.54 / 0.13 | 0.24 / 0.50 / 0.15 | +0.09 / +0.03 / +0.28 | no |
| self200 | 30m | 78 | +0.31 | 91% | +0.24 | 83% | +0.22 | 82% | 0.69 / 1.40 / 0.29 | 0.77 / 1.27 / 0.44 | 0.56 / 1.04 / 0.36 | +0.74 / +0.29 / +0.86 | **helps** |
| self200 | 1h | 78 | -0.04 | 32% | +0.30 | 87% | +0.12 | 82% | 1.37 / 2.78 / 0.46 | 1.24 / 2.73 / 0.67 | 1.23 / 1.97 / 0.56 | -0.37 / -0.03 / +0.47 | no |
| self200 | 2h | 78 | +0.08 | 91% | -0.11 | 26% | +0.22 | 81% | 1.95 / 3.42 / 0.58 | 1.74 / 3.41 / 0.86 | 1.54 / 4.40 / 0.71 | +0.08 / -0.71 / +0.47 | no |
| self200 | 4h | 78 | +0.07 | 83% | +0.35 | 85% | +0.08 | 60% | 2.45 / 4.65 / 0.66 | 2.02 / 4.32 / 0.85 | 1.94 / 3.31 / 0.82 | +0.43 / +0.10 / +0.20 | **helps** |
| self200_breadth | 5m | 78 | -0.89 | 15% | -0.85 | 15% | -0.99 | 6% | 0.01 / 0.01 / 0.00 | 0.00 / 0.02 / 0.01 | 0.01 / 0.03 / 0.01 | +0.41 / +0.06 / -0.12 | no |
| self200_breadth | 15m | 78 | -0.30 | 9% | -0.38 | 8% | -0.49 | 0% | 0.22 / 0.46 / 0.09 | 0.23 / 0.38 / 0.13 | 0.28 / 0.56 / 0.22 | -0.02 / -0.22 / -0.36 | no |
| self200_breadth | 30m | 78 | +0.09 | 62% | +0.02 | 54% | -0.16 | 31% | 0.69 / 1.40 / 0.29 | 0.72 / 1.18 / 0.46 | 0.63 / 1.18 / 0.50 | +0.78 / +0.38 / +0.20 | no |
| self200_breadth | 1h | 78 | -0.04 | 38% | -0.05 | 35% | -0.03 | 40% | 1.37 / 2.78 / 0.46 | 1.08 / 2.50 / 0.70 | 1.14 / 2.79 / 0.72 | -0.09 / -0.03 / +0.09 | no |
| self200_breadth | 2h | 78 | -0.03 | 37% | +0.04 | 69% | +0.00 | 53% | 1.95 / 3.42 / 0.58 | 1.51 / 3.46 / 0.93 | 1.54 / 3.36 / 0.92 | -0.10 / +0.02 / +0.00 | no |
| self200_breadth | 4h | 78 | +0.12 | 95% | +0.26 | 94% | +0.01 | 54% | 2.45 / 4.65 / 0.66 | 1.96 / 4.62 / 0.96 | 1.70 / 3.58 / 0.96 | +0.29 / +0.26 / -0.10 | no |

## The ranking rule behind the gates

The ranking rule (hold the coins that rose most) was the only family whose timing skill stayed above the luck rate in 2022, and it still lost money. Here its 96 specs stand behind the same gates. Declared in `config/static_state_xs_v1.yaml`.

*Timing value* is the log of the gated rule's book wealth over its placebo's: the same gate path moved round by half inside each year, so the time in the market is equal and only the timing differs. Positive means the gate was open at better times than a gate open equally long at other times. Medians over the rules.

| Gate | Timeframe | Rules paired | Timing value 2020 | Beat placebo 2020 | Timing value 2021 | Beat placebo 2021 | Timing value 2022 | Beat placebo 2022 | Median wealth, rule alone (20 / 21 / 22) | Behind the gate | Behind the placebo | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breadth200 | 5m | 16 | -0.11 | 38% | -0.23 | 12% | +0.01 | 50% | 0.20 / 0.90 / 0.17 | 0.03 / 0.11 / 0.06 | 0.04 / 0.14 / 0.09 | no |
| breadth200 | 15m | 16 | -0.08 | 31% | -0.39 | 0% | +0.06 | 69% | 0.68 / 1.76 / 0.38 | 0.38 / 0.63 / 0.29 | 0.42 / 0.96 / 0.33 | no |
| breadth200 | 30m | 16 | +0.15 | 75% | +0.12 | 100% | +0.38 | 94% | 1.08 / 2.41 / 0.48 | 0.91 / 1.97 / 0.60 | 0.66 / 1.73 / 0.46 | **helps** |
| breadth200 | 1h | 16 | -0.15 | 0% | -0.23 | 6% | +0.32 | 100% | 1.52 / 2.90 / 0.55 | 1.28 / 2.40 / 0.77 | 1.45 / 2.93 / 0.58 | no |
| breadth200 | 2h | 16 | -0.10 | 0% | -0.07 | 19% | +0.21 | 100% | 1.87 / 3.24 / 0.62 | 1.51 / 3.70 / 0.90 | 1.69 / 3.89 / 0.72 | no |
| breadth200 | 4h | 16 | +0.25 | 100% | +0.07 | 81% | +0.11 | 75% | 2.17 / 3.67 / 0.65 | 1.91 / 4.11 / 0.92 | 1.41 / 3.85 / 0.84 | **helps** |
| self200 | 5m | 16 | -0.30 | 12% | +0.49 | 100% | +0.05 | 62% | 0.20 / 0.90 / 0.17 | 0.04 / 0.31 / 0.08 | 0.05 / 0.18 / 0.10 | no |
| self200 | 15m | 16 | +0.09 | 69% | +0.15 | 94% | +0.13 | 81% | 0.68 / 1.76 / 0.38 | 0.49 / 1.10 / 0.35 | 0.44 / 0.95 / 0.34 | **helps** |
| self200 | 30m | 16 | +0.44 | 100% | +0.57 | 100% | +0.29 | 81% | 1.08 / 2.41 / 0.48 | 1.18 / 2.19 / 0.57 | 0.63 / 1.24 / 0.48 | **helps** |
| self200 | 1h | 16 | -0.01 | 31% | +0.52 | 100% | +0.10 | 75% | 1.52 / 2.90 / 0.55 | 1.59 / 3.04 / 0.72 | 1.50 / 1.76 / 0.66 | no |
| self200 | 2h | 16 | +0.07 | 81% | -0.02 | 38% | +0.01 | 56% | 1.87 / 3.24 / 0.62 | 1.79 / 3.72 / 0.80 | 1.59 / 3.60 / 0.80 | no |
| self200 | 4h | 16 | +0.19 | 100% | +0.33 | 100% | -0.07 | 38% | 2.17 / 3.67 / 0.65 | 2.09 / 3.70 / 0.79 | 1.65 / 2.68 / 0.82 | no |
| self200_breadth | 5m | 16 | -0.25 | 38% | -0.42 | 0% | -0.38 | 0% | 0.20 / 0.90 / 0.17 | 0.03 / 0.13 / 0.07 | 0.05 / 0.19 / 0.11 | no |
| self200_breadth | 15m | 16 | -0.24 | 0% | -0.32 | 0% | -0.28 | 0% | 0.68 / 1.76 / 0.38 | 0.37 / 0.63 / 0.31 | 0.47 / 0.93 / 0.42 | no |
| self200_breadth | 30m | 16 | +0.12 | 75% | +0.14 | 100% | +0.06 | 75% | 1.08 / 2.41 / 0.48 | 0.99 / 1.96 / 0.61 | 0.77 / 1.71 / 0.57 | **helps** |
| self200_breadth | 1h | 16 | -0.10 | 12% | -0.08 | 0% | +0.04 | 62% | 1.52 / 2.90 / 0.55 | 1.30 / 2.56 / 0.79 | 1.41 / 2.85 / 0.76 | no |
| self200_breadth | 2h | 16 | -0.10 | 6% | +0.04 | 81% | -0.01 | 31% | 1.87 / 3.24 / 0.62 | 1.49 / 3.87 / 0.91 | 1.64 / 3.54 / 0.93 | no |
| self200_breadth | 4h | 16 | +0.16 | 94% | +0.19 | 88% | -0.01 | 31% | 2.17 / 3.67 / 0.65 | 1.88 / 3.97 / 0.94 | 1.60 / 3.31 / 0.97 | no |

## The 200-day average as a market switch

The expectancy ledger showed that BTC closed below its 200-day average on every scored day of 2022. So three slow switches were declared afterwards (`config/static_state_slow_v1.yaml`): trade only while BTC is above its 200-day average (`btc200d`), only while the coin itself is (`self200d`), and only while at least half of the ten coins are (`breadth200d`). They were built after seeing that they avoid the one falling year in the data, so nothing below is a test. It is the price list: what each switch gave up in the rising years and what it saved in 2022.

| Switch | 2020 | 2021 | 2022 (from 15 January) |
|---|---|---|---|
| BTC above its 200-day average | 78% on, 5 flips | 71% on, 19 flips | 0% on, 0 flips |
| At least half the coins above theirs | 79% on, 3 flips | 90% on, 15 flips | 3% on, 6 flips |

A coin against its own 200-day average flips more often; over the ten coins that is 10 separate switches.

Median over the rules of each timeframe. *Timing value* is reported as for every gate but carries no verdict here: where a switch is off all year its placebo is off all year too. By the rule used for the other gates (timing value above zero and at least 60% of rules beating their placebo, in each year) the coin's own 200-day switch would pass at 1h, 2h, 4h and the other two nowhere. The declaration gave no verdict in advance, so that is reported and not claimed.

| Gate | Timeframe | Rules paired | Timing value 2020 | Beat placebo 2020 | Timing value 2021 | Beat placebo 2021 | Timing value 2022 | Beat placebo 2022 | Median wealth, rule alone (20 / 21 / 22) | Behind the gate | Behind the placebo | Timing value on buy and hold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breadth200d | 5m | 78 | -0.10 | 26% | -0.21 | 5% | +0.02 | 59% | 0.01 / 0.01 / 0.00 | 0.01 / 0.02 / 0.79 | 0.01 / 0.02 / 0.76 | +0.12 / -0.43 / -0.03 |
| breadth200d | 15m | 78 | +0.00 | 51% | -0.15 | 10% | -0.02 | 36% | 0.22 / 0.46 / 0.09 | 0.29 / 0.46 / 0.83 | 0.28 / 0.53 / 0.88 | +0.14 / -0.43 / -0.03 |
| breadth200d | 30m | 78 | +0.04 | 64% | -0.13 | 10% | -0.00 | 45% | 0.69 / 1.40 / 0.29 | 0.73 / 1.29 / 0.89 | 0.67 / 1.47 / 0.90 | +0.14 / -0.43 / -0.03 |
| breadth200d | 1h | 78 | +0.00 | 51% | -0.08 | 22% | -0.02 | 37% | 1.37 / 2.78 / 0.46 | 1.17 / 2.52 / 0.92 | 1.22 / 2.81 / 0.93 | +0.15 / -0.43 / -0.03 |
| breadth200d | 2h | 78 | +0.02 | 55% | -0.05 | 37% | -0.02 | 37% | 2.01 / 3.42 / 0.58 | 1.66 / 3.15 / 0.94 | 1.61 / 3.34 / 0.95 | +0.15 / -0.44 / -0.03 |
| breadth200d | 4h | 78 | -0.02 | 42% | -0.03 | 41% | -0.05 | 21% | 2.53 / 4.65 / 0.66 | 1.88 / 4.16 / 0.92 | 1.92 / 4.18 / 0.97 | +0.15 / -0.44 / -0.03 |
| btc200d | 5m | 78 | -0.11 | 24% | +0.21 | 85% | +0.00 | 0% | 0.01 / 0.01 / 0.00 | 0.01 / 0.05 / 1.00 | 0.01 / 0.04 / 1.00 | +0.04 / +0.09 / +0.00 |
| btc200d | 15m | 78 | -0.06 | 38% | +0.17 | 77% | +0.00 | 0% | 0.22 / 0.46 / 0.09 | 0.29 / 0.62 / 1.00 | 0.28 / 0.48 / 1.00 | +0.06 / +0.09 / +0.00 |
| btc200d | 30m | 78 | -0.01 | 45% | +0.31 | 79% | +0.00 | 0% | 0.69 / 1.40 / 0.29 | 0.69 / 1.35 / 1.00 | 0.67 / 1.20 / 1.00 | +0.06 / +0.10 / +0.00 |
| btc200d | 1h | 78 | -0.04 | 32% | +0.46 | 83% | +0.00 | 0% | 1.37 / 2.78 / 0.46 | 1.12 / 2.64 / 1.00 | 1.24 / 1.63 / 1.00 | +0.07 / +0.09 / +0.00 |
| btc200d | 2h | 78 | -0.03 | 41% | +0.49 | 87% | +0.00 | 0% | 2.01 / 3.42 / 0.58 | 1.61 / 3.03 / 1.00 | 1.60 / 2.04 / 1.00 | +0.07 / +0.09 / +0.00 |
| btc200d | 4h | 78 | -0.06 | 28% | +0.50 | 86% | +0.00 | 0% | 2.53 / 4.65 / 0.66 | 1.81 / 4.13 / 1.00 | 1.94 / 2.43 / 1.00 | +0.07 / +0.09 / +0.00 |
| self200d | 5m | 78 | -0.05 | 36% | +0.07 | 69% | +0.04 | 68% | 0.01 / 0.01 / 0.00 | 0.03 / 0.03 / 0.61 | 0.03 / 0.03 / 0.58 | +0.05 / +0.00 / -0.03 |
| self200d | 15m | 78 | -0.02 | 41% | +0.04 | 64% | +0.00 | 51% | 0.22 / 0.46 / 0.09 | 0.34 / 0.53 / 0.76 | 0.34 / 0.50 / 0.78 | +0.06 / +0.00 / -0.03 |
| self200d | 30m | 78 | +0.02 | 55% | +0.15 | 73% | +0.00 | 50% | 0.69 / 1.40 / 0.29 | 0.76 / 1.29 / 0.87 | 0.71 / 1.10 / 0.86 | +0.07 / -0.00 / -0.03 |
| self200d | 1h | 78 | +0.08 | 74% | +0.20 | 87% | +0.02 | 63% | 1.37 / 2.78 / 0.46 | 1.22 / 2.12 / 0.92 | 1.20 / 1.77 / 0.89 | +0.07 / -0.01 / -0.03 |
| self200d | 2h | 78 | +0.13 | 83% | +0.20 | 85% | +0.05 | 78% | 2.01 / 3.42 / 0.58 | 1.71 / 2.42 / 0.95 | 1.47 / 1.97 / 0.92 | +0.07 / -0.02 / -0.02 |
| self200d | 4h | 78 | +0.13 | 90% | +0.18 | 87% | +0.02 | 69% | 2.53 / 4.65 / 0.66 | 1.92 / 3.12 / 0.96 | 1.66 / 2.44 / 0.94 | +0.07 / -0.02 / -0.02 |

## The frozen lists on thirty other coins

Every list in this tree was chosen on ten coins that move largely together. Here the frozen strategies run, spec for spec, on 30 other coins over the same three years: the largest Binance USDT pairs of late 2019 outside the ten, as knowable on 1 January 2020, including pairs that have since left the venue. The years are seen years; the coins are not. Declared in `config/static_wider_v1.yaml`. 15m to 4h.

Holding the coins, equal weight: 2020 2.33, 2021 8.37, 2022 0.27.

| List | Strategies | 2020 median wealth | 2020 above 1.0 | 2020 timing skill (10% by luck) | 2020 beat holding for the same time in | 2021 median wealth | 2021 above 1.0 | 2021 timing skill (10% by luck) | 2021 beat holding for the same time in | 2022 median wealth | 2022 above 1.0 | 2022 timing skill (10% by luck) | 2022 beat holding for the same time in | Pass the three-year rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Every textbook rule | 390 | 0.79 | 38% | 14% | 36% | 1.40 | 63% | 16% | 43% | 0.36 | 0% | 4% | 34% | 5 (1%) |
| Controls | 10 | 1.60 | 80% | 0% | 90% | 3.48 | 90% | 10% | 50% | 0.43 | 0% | 10% | 80% | 0 (0%) |
| Frozen settings (before 2022) | 54 | 1.07 | 59% | 20% | 56% | 2.26 | 98% | 20% | 76% | 0.53 | 0% | 6% | 37% | 3 (6%) |
| Frozen layered strategies (before 2022) | 180 | 0.97 | 43% | 12% | 37% | 1.88 | 98% | 42% | 87% | 0.81 | 1% | 1% | 50% | 4 (2%) |
| Three-year passers, bare rules | 13 | 1.12 | 69% | 46% | 62% | 1.92 | 100% | 31% | 85% | 0.54 | 0% | 23% | 54% | 3 (23%) |
| Three-year passers, consensus | 2 | 1.07 | 100% | 0% | 0% | 2.02 | 100% | 0% | 100% | 0.81 | 0% | 0% | 0% | 0 (0%) |

The wealth above is the runner's book, which rebalances to equal weight every bar. The same lists with the capital split once over the coins at the start of each year and never rebalanced (median wealth):

| List | 2020 | 2021 | 2022 |
|---|---|---|---|
| Every textbook rule | 0.80 | 1.61 | 0.37 |
| Controls | 1.47 | 4.33 | 0.41 |
| Frozen settings (before 2022) | 1.14 | 2.47 | 0.54 |
| Frozen layered strategies (before 2022) | 0.97 | 2.05 | 0.81 |
| Three-year passers, bare rules | 1.15 | 2.20 | 0.55 |
| Three-year passers, consensus | 1.18 | 2.74 | 0.82 |
| Holding the coins | 2.03 | 10.62 | 0.26 |

Every textbook rule on the 30 coins, by family, with the timing-skill share of the same rules and timeframes on the ten coins in the last column (10% is the luck rate):

| Family | Rules x timeframes | 2020 median wealth | 2020 timing skill | 2021 median wealth | 2021 timing skill | 2022 median wealth | 2022 timing skill | Timing skill on the ten coins (20 / 21 / 22) |
|---|---|---|---|---|---|---|---|---|
| Moving-average rules | 150 | 1.19 | 16% | 2.42 | 18% | 0.41 | 1% | 43% / 52% / 3% |
| Trend oscillators | 65 | 0.42 | 5% | 0.94 | 3% | 0.21 | 0% | 28% / 38% / 0% |
| Channels and breakouts | 70 | 0.66 | 0% | 1.19 | 4% | 0.39 | 0% | 34% / 41% / 0% |
| Volume and order flow | 50 | 0.41 | 0% | 0.76 | 0% | 0.19 | 0% | 28% / 18% / 0% |
| Mean reversion | 55 | 0.84 | 47% | 1.40 | 56% | 0.49 | 24% | 27% / 44% / 13% |

The strategies that passed the three-year rule on the ten coins, on these coins:

| Strategy | Wealth 2020 | 2021 | 2022 | Worst fall 2022 | Holding 2022 | Timing can afford 2022 (bp a side) | p 2020 | p 2021 | p 2022 | Round trips, three years |
|---|---|---|---|---|---|---|---|---|---|---|
| `vote(0.6,0.4)|time_4h|of[14:6c3dbc]` | 1.11 | 2.11 | 0.80 | -32% | 0.26 | -3.8 | 0.472 | 0.121 | 0.570 | 2332 |
| `vote(0.7,0.3)|time_4h|of[14:6c3dbc]` | 1.03 | 1.92 | 0.82 | -31% | 0.26 | -6.7 | 0.626 | 0.167 | 0.563 | 1962 |
| `atr_channel(20,2)|time_4h` | 1.04 | 1.92 | 0.77 | -31% | 0.26 | -8.4 | 0.712 | 0.184 | 0.618 | 2379 |
| `keltner(20,2)|time_4h` | 0.99 | 1.79 | 0.82 | -27% | 0.26 | -5.6 | 0.773 | 0.199 | 0.578 | 1958 |
| `range_expansion(20,1.5)|time_4h` | 1.12 | 1.61 | 0.84 | -23% | 0.26 | -4.5 | 0.535 | 0.236 | 0.554 | 2019 |
| `rsi2_pullback(200,2,10,5)|time_2h` | 1.30 | 1.71 | 0.96 | -8% | 0.27 | +14.0 | 0.001 | 0.001 | 0.061 | 7341 |
| `ibs_revert(0.2,0.8)|time_2h` | 1.03 | 3.44 | 0.22 | -78% | 0.27 | +2.4 | 0.001 | 0.000 | 0.074 | 40787 |
| `cvd_trend(50)|time_2h` | 1.22 | 2.26 | 0.54 | -48% | 0.27 | -2.3 | 0.215 | 0.551 | 0.778 | 8370 |
| `hma_cross(21,55)|time_1h` | 1.72 | 3.50 | 0.41 | -62% | 0.27 | +6.0 | 0.011 | 0.051 | 0.237 | 20850 |
| `zlema_cross(21,55)|time_1h` | 1.55 | 2.61 | 0.39 | -63% | 0.27 | +3.5 | 0.072 | 0.263 | 0.383 | 17509 |
| `range_expansion(20,1.5)|time_1h` | 0.78 | 1.38 | 0.69 | -34% | 0.27 | -0.1 | 0.884 | 0.231 | 0.501 | 8545 |
| `rsi2_pullback(200,2,10,5)|time_1h` | 1.22 | 1.82 | 0.88 | -14% | 0.27 | +10.1 | 0.000 | 0.000 | 0.006 | 15225 |
| `cvd_trend(50)|time_1h` | 0.86 | 1.26 | 0.37 | -64% | 0.27 | -3.8 | 0.582 | 0.972 | 0.923 | 18278 |
| `dema_cross(21,55)|time_30m` | 1.00 | 2.38 | 0.33 | -70% | 0.28 | +2.6 | 0.305 | 0.210 | 0.435 | 24209 |
| `linreg_slope(50)|time_30m` | 1.61 | 2.78 | 0.45 | -61% | 0.28 | +4.4 | 0.073 | 0.326 | 0.369 | 15651 |

Every textbook rule, coin by coin, by the coin's 2019 liquidity. The lower 15 traded thinly in 2019, so 12 basis points a side is optimistic for them; the last two rows repeat the run at 24.

| Coins | 2020 median rule-coin wealth | 2020 median holding | 2020 timing skill, per coin | 2021 median rule-coin wealth | 2021 median holding | 2021 timing skill, per coin | 2022 median rule-coin wealth | 2022 median holding | 2022 timing skill, per coin |
|---|---|---|---|---|---|---|---|---|---|
| top 15 by 2019 volume | 0.61 | 1.39 | 8% | 0.92 | 3.92 | 19% | 0.33 | 0.24 | 8% |
| lower 15 | 0.54 | 1.59 | 9% | 0.64 | 4.10 | 12% | 0.29 | 0.17 | 9% |
| top 15 by 2019 volume, at twice the cost | 0.39 | 1.39 | 8% | 0.58 | 3.92 | 19% | 0.21 | 0.24 | 8% |
| lower 15, at twice the cost | 0.35 | 1.59 | 9% | 0.39 | 4.10 | 12% | 0.18 | 0.17 | 9% |

## The falling year on the liquid coins of 1 January 2022

The 2020 coin list cannot hold coins that listed later, and the worst failure of 2022, LUNA, listed later. This read re-ranks on 1 January 2022: the 30 largest USDT pairs of late 2021 outside the ten. LUNA is in it; its series ends at the trading halt of 13 May 2022 near $0.00005, and the different token the venue later listed under the same symbol is cut out. FTT ranked 51st and is not in it. One year, already spent: descriptive. Declared in `config/static_wider_2022_v1.yaml`. 1h to 4h, scored from 15 January.

**Two ways to keep the book.** *Split once*: the capital is divided equally over the coins on 15 January and each coin's share then runs on its own; a coin that goes to zero can cost at most its one share. *Rebalanced every bar*: the runner's usual book, which tops a falling coin back up to an equal share at every bar and so keeps feeding a collapse. For the tail question split once is the honest book, and it is the first column. (The pipeline session raised this before the run.)

Holding the 30 coins ended 2022 at 0.17 split once, and at 0.15 rebalanced every bar.

| List | Strategies | Median wealth 2022, split once | Rebalanced every bar | Above 1.0 (split once) | Timing skill (10% by luck) | Beat holding for the same time in |
|---|---|---|---|---|---|---|
| Every textbook rule | 234 | 0.49 | 0.49 | 0% | 4% | 59% |
| Controls | 6 | 0.34 | 0.29 | 0% | 17% | 67% |
| Frozen settings (before 2022) | 42 | 0.59 | 0.60 | 0% | 5% | 67% |
| Frozen layered strategies (before 2022) | 142 | 0.83 | 0.84 | 1% | 1% | 66% |
| Three-year passers, bare rules | 11 | 0.72 | 0.73 | 0% | 18% | 82% |
| Three-year passers, consensus | 2 | 0.75 | 0.77 | 0% | 0% | 50% |

### LUNA alone

Holding LUNA from 15 January to the halt ended at 0.00000 of the stake: a total loss. Each textbook rule on LUNA alone, by family (wealth at the halt from 1.00):

| Family | Rules x timeframes | Median wealth | Worst | Best | Kept more than half |
|---|---|---|---|---|---|
| Moving-average rules | 90 | 0.95 | 0.00 | 1.34 | 87% |
| Trend oscillators | 39 | 0.95 | 0.00 | 1.70 | 90% |
| Channels and breakouts | 42 | 0.97 | 0.00 | 1.72 | 95% |
| Volume and order flow | 30 | 0.78 | 0.00 | 2.99 | 70% |
| Mean reversion | 30 | 0.00 | 0.00 | 1.21 | 17% |
| Controls | 6 | 0.00 | 0.00 | 0.00 | 0% |

## What is frozen for 2023, and what has not been done

**2023 has not been fetched or read.** The lists are fixed in `config/static_sealed_2023_freeze.yaml` and the runs are declared in `config/static_sealed_2023_*.yaml`. Reading the year spends it, cannot be undone, and is the owner's decision.

Lists frozen before 2022 was read go again, unchanged: 2022 was their first clean read and 2023 would be their second. The lists below were fixed in this round, with 2020 to 2022 all seen, and 2023 would be their first clean read.

| Fixed in round three | Strategies |
|---|---|
| Consensus specs passing the three-year rule | 2 |
| Bare rules passing the three-year rule | 13 |
| Clock twins (fast clock for a slow rule), where a ratio paid | 0 |
| Frozen settings behind a market-state gate that helped | 40 |
| Frozen ranking rules behind a gate that helped | 39 |
| Frozen settings behind each 200-day switch (hypothesis) | 168 |

Gates that passed the three-year timing-value rule: rules breadth200@30m, breadth200@4h, self200@30m, self200@4h; ranking rules breadth200@30m, breadth200@4h, self200@15m, self200@30m, self200_breadth@30m.

Marks for 2023, written now: timing skill (shift-test p at most 0.10) and timing that pays its own costs against holding for the same time in the market. Profit is reported and is not a mark, because 2023 is expected to be a rising year and profit is free for anything long.

The same first-read lists are a book that can be paper traded now as a forward test: `config/paper_book_frozen_v3.yaml`.

### The first-read lists as books, on the years already seen

Each list as one equal-weight book of its strategies: wealth at the end of each year from 1.00, with the worst fall inside the year in brackets. The book is rebalanced to equal weight every day and that rebalancing is not charged. **These lists were chosen on these three years**, so the figures say what was chosen, not what to expect. 2022 is scored from 15 January.

| Book | Strategies | 2020 | 2021 | 2022 |
|---|---|---|---|---|
| 4h breakout consensus (2) | 2 | 2.21 (-9%) | 4.63 (-14%) | 0.99 (-21%) |
| Bare rules passing the three-year rule | 13 | 2.09 (-11%) | 3.66 (-19%) | 0.70 (-33%) |
| Frozen settings behind a helping gate | 40 | 1.80 (-12%) | 3.74 (-17%) | 0.82 (-25%) |
| Ranking rules behind a helping gate | 39 | 1.36 (-11%) | 2.70 (-19%) | 0.75 (-26%) |
| Frozen settings behind the 200-day switches | 168 | 1.76 (-14%) | 3.65 (-16%) | 0.96 (-4%) |
| Holding the ten coins | - | 3.91 (-62%) | 12.96 (-62%) | 0.30 (-71%) |

## What was not done, and the limits of this round

- **2023 is unread.** Every list above was fixed on years already seen. Until 2023 is read, or the frozen book has traded forward on paper for long enough, they are hypotheses.
- **One falling year.** 2022 is the only bear market in the data and it is spent. A 200-day switch that sat out one bear market has one observation.
- **Costs on thin coins.** The lower 15 of the other-coin list traded one to two million dollars a day in 2019. Their results at 12 basis points a side are optimistic; the table at twice the cost is the more honest one.
- **Event triggers, sizing and grids were not run.** The old project's records on them are negative (bought spikes and volume climaxes lost to random entries; volatility targeting and blends diluted returns; long-only grids lost at every setting). They are listed, not re-tested.
- **Mean reversion on small coins** shows timing skill and loses to costs and to collapses. Whether a slower exit, a trend condition or limit orders keep the skill and lose the tail is the open question it leaves.
- **Exact ties.** A rule that compares two equal values can land on either side in the last digit. A shared gate (BTC, breadth) that flips on such a bar moves every coin at once: the pipeline session measured 0.3% to 0.7% of a year from a single hour. The rule library was deliberately not changed before the 2023 read, because lists frozen under one library must be read under it.
- **The book convention.** A book here compounds the equal-weight mean of its strategies' returns, rebalanced every bar or day and not charged. Where a coin collapses that convention overstates the loss, and the tail read uses capital split once instead.
- **FX** is still waiting for certified data.
