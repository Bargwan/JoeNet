"""
Meld search on card-count tensors (see tensors.py for the layout).

A meld is a tuple:
  ('run', suit, start) - 4 cards of `suit` at positions start..start+3
                         (position 0 = low Ace, 13 = high Ace)
  ('set', rank)        - 3 cards of `rank`. Which suits doesn't matter: any
                         leftover card of that rank can go straight onto the set.
Melds are minimum size; longer melds are made by placing Key Cards afterwards.

Results are cached by hand, since agents ask about the same hands many times.
"""
from functools import lru_cache

import numpy as np

from tensors import remove_card


def _key(tensor):
    return np.ascontiguousarray(tensor, dtype=np.int8).tobytes()


def find_melds(tensor, sets_needed, runs_needed):
    """One combination of melds meeting the objective (a tuple of melds), or None."""
    combinations = _cached_combinations(_key(tensor), sets_needed, runs_needed)
    return combinations[0] if combinations else None


def find_all_melds(tensor, sets_needed, runs_needed):
    """Every distinct combination of melds meeting the objective (possibly none)."""
    return list(_cached_combinations(_key(tensor), sets_needed, runs_needed))


@lru_cache(maxsize=65536)
def _cached_combinations(tensor_bytes, sets_needed, runs_needed):
    tensor = np.frombuffer(tensor_bytes, dtype=np.int8).reshape(4, 14)
    rows = tensor.tolist()
    candidates = _candidate_melds(rows)
    return tuple(tuple(combination) for combination in
                 _combine(rows, sets_needed, runs_needed, candidates, 0))


def _candidate_melds(rows):
    """Every meld the hand could make on its own: runs first, then sets."""
    runs = [('run', suit, start) for suit in range(4) for start in range(11)
            if all(count >= 1 for count in rows[suit][start:start + 4])]
    sets = [('set', rank) for rank in range(13) if sum(row[rank] for row in rows) >= 3]
    return runs + sets


def _combine(rows, sets_needed, runs_needed, candidates, start):
    """
    Yields each combination once: candidates are tried in list order, never going
    back to an earlier one. Repeating a candidate is allowed (two sets of 7s, or
    two identical runs).
    """
    if sets_needed == 0 and runs_needed == 0:
        yield []
        return
    for i in range(start, len(candidates)):
        meld = candidates[i]
        if (meld[0] == 'run' and runs_needed == 0) or (meld[0] == 'set' and sets_needed == 0):
            continue
        remaining = _remove_meld_rows(rows, meld)
        if remaining is None:
            continue
        for rest in _combine(remaining, sets_needed - (meld[0] == 'set'),
                             runs_needed - (meld[0] == 'run'), candidates, i):
            yield [meld] + rest


def _set_suits(rows, rank):
    """The suits of the 3 cards a set of `rank` uses: the most plentiful suits first."""
    counts = [rows[suit][rank] for suit in range(4)]
    suits = []
    for _ in range(3):
        suit = max(range(4), key=lambda s: counts[s])
        if counts[suit] == 0:
            return None
        counts[suit] -= 1
        suits.append(suit)
    return suits


def _meld_cards_rows(rows, meld):
    if meld[0] == 'run':
        _, suit, start = meld
        if not (0 <= start <= 10 and all(c >= 1 for c in rows[suit][start:start + 4])):
            return None
        return [(suit, pos % 13) for pos in range(start, start + 4)]
    _, rank = meld
    suits = _set_suits(rows, rank)
    return None if suits is None else [(suit, rank) for suit in suits]


def _remove_meld_rows(rows, meld):
    cards = _meld_cards_rows(rows, meld)
    if cards is None:
        return None
    remaining = [list(row) for row in rows]
    for suit, rank in cards:
        for column in (0, 13) if rank == 0 else (rank,):
            remaining[suit][column] = max(remaining[suit][column] - 1, 0)
    return remaining


def meld_cards(tensor, meld):
    """The (suit, rank) of each card a meld takes from this hand tensor, or None if missing."""
    return _meld_cards_rows(tensor.tolist(), meld)


def remove_meld(tensor, meld):
    """A copy of the hand tensor without the meld's cards, or None if they aren't there."""
    cards = meld_cards(tensor, meld)
    if cards is None:
        return None
    remaining = tensor.copy()
    for suit, rank in cards:
        remove_card(remaining, suit, rank)
    return remaining
