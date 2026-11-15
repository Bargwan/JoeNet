"""Tests for the behaviour model (behaviour.py)."""
import numpy as np
import pytest

from behaviour import let_go, link_counts, objective_kind, take_chance
from cards import Rank, Suit
from config import JoeConfig

PARAMS = {'set': 1.0, 'run1': 1.0, 'run2': 0.5, 'run3': 0.25, 'gamma': 1.0}
TAKE = {'bias': -2.0, 'set': 1.0, 'run1': 1.0, 'run2': 0.5, 'run3': 0.25, 'low': 0.3}


def _hand(*cards):
    h = np.zeros((4, 13))
    for suit, rank in cards:
        h[suit, rank % 13] += 1
    return h


def test_objective_kinds():
    assert objective_kind(2, 0) == 'sets'
    assert objective_kind(0, 3) == 'runs'
    assert objective_kind(1, 2) == 'mixed'


def test_link_counts_same_rank_and_run_distances():
    links = link_counts(_hand((Suit.SPADES, Rank.FIVE), (Suit.HEARTS, Rank.FIVE),
                              (Suit.SPADES, Rank.SEVEN)))
    assert links[0, Suit.CLUBS, Rank.FIVE] == 2          # two 5s held
    assert links[1, Suit.SPADES, Rank.SIX] == 2          # next to the 5 and the 7
    assert links[2, Suit.SPADES, Rank.FIVE] == 1         # the 7 is two away
    assert links[1, Suit.HEARTS, Rank.SIX] == 1


def test_the_ace_is_next_to_both_the_two_and_the_king():
    links = link_counts(_hand((Suit.HEARTS, Rank.TWO), (Suit.HEARTS, Rank.KING)))
    assert links[1, Suit.HEARTS, Rank.ACE] == 2
    # but a run doesn't wrap: the King and the 2 are not two apart
    assert links[2, Suit.HEARTS, Rank.KING] == 0


def test_expected_copies_work_like_counts():
    h = _hand((Suit.SPADES, Rank.FIVE)) * 0.5
    assert link_counts(h)[1, Suit.SPADES, Rank.SIX] == pytest.approx(0.5)


def test_an_unlinked_costly_card_is_let_go_first():
    hand = _hand((Suit.SPADES, Rank.FIVE), (Suit.SPADES, Rank.SIX), (Suit.HEARTS, Rank.KING),
                 (Suit.CLUBS, Rank.THREE))
    kappa = let_go(hand, 'runs', JoeConfig(), PARAMS)
    assert kappa[Suit.HEARTS, Rank.KING] > kappa[Suit.CLUBS, Rank.THREE] > kappa[Suit.SPADES, Rank.FIVE]


def test_a_card_that_links_is_taken_more_often():
    hand = _hand((Suit.SPADES, Rank.FIVE), (Suit.SPADES, Rank.SIX))
    take = take_chance(hand, 'runs', JoeConfig(), params=TAKE)
    assert take[Suit.SPADES, Rank.SEVEN] > take[Suit.HEARTS, Rank.QUEEN]
    assert np.all((take > 0) & (take < 1))


def test_a_card_they_might_draw_counts_their_whole_pair_as_set_links():
    from behaviour import discard_utility
    pair = _hand((Suit.SPADES, Rank.NINE), (Suit.HEARTS, Rank.NINE))
    params = {'set': 1.0, 'run1': 0.0, 'run2': 0.0, 'run3': 0.0, 'gamma': 0.0}
    u = discard_utility(pair, 'sets', JoeConfig(), params)
    assert u[Suit.CLUBS, Rank.NINE] == pytest.approx(-2.0)    # not held: both 9s link
    assert u[Suit.SPADES, Rank.NINE] == pytest.approx(-1.0)   # held: the other 9 links
