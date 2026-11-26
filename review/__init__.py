"""Review: descriptions of what was available and what a strategy did with it.

The move finder (``review.moves``) cuts a price series into rises, falls and ranges with a
fixed rule, for describing opportunity after the fact. It looks ahead by design, since a
turning point is known only after the reversal. So nothing under ``strategy/``, which makes
decisions, may import this package; ``tests/test_review.py`` fails if anything does.

  moves    the move finder: a zigzag on closes, K x ATR(22) reversal, legs labelled by size
  dissect  a position path scored against those moves: participation, capture, lag, what
           was left, losers inside rises, the share of falls taken, the cost of ranges
  horizon  a strategy's horizon profile from its round trips: typical hold against the hold
           that made the money, bands in clock time, the top tenth's share, whipsaw rides
"""
