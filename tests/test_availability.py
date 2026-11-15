"""Tests for the availability model (availability.py)."""
import numpy as np
import pytest

from availability import Availability, turns_left
from belief_state import BeliefState
from cards import Card, Rank, Suit
from player_view import PlayerView
from tests.test_utils import ctx_with_hand


def _model(hand_cards, round_idx=1):
    ctx = ctx_with_hand(hand_cards, round_idx=round_idx)
    view = PlayerView(ctx, 0)
    hand = view.me.private_hand
    wanted = np.ones((4, 13))
    return Availability(view, BeliefState(view), hand, wanted), hand


@pytest.mark.parametrize('players', [3, 4])
def test_turns_left_is_a_distribution_for_every_round_and_circuit(players):
    for round_idx in range(7):
        for circuit in range(30):
            dist = turns_left(players, round_idx, circuit)
            assert dist.min() >= 0 and dist.sum() == pytest.approx(1)


def test_chances_grow_with_turns_and_start_at_nothing():
    model, _ = _model([Card(Suit.SPADES, Rank.FIVE)])
    assert np.all(model.have_one[:, :, 0] == 0)        # no turns: no new cards
    assert np.all(np.diff(model.have_one, axis=2) >= 0)


def test_a_held_meld_is_certain():
    run = [Card(Suit.HEARTS, r) for r in (Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.EIGHT)]
    sets = [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS)]
    model, hand = _model(run + sets)
    assert np.allclose(model.runs_chance(hand, 1), 1)
    assert np.allclose(model.sets_chance(hand, 1), 1)


def test_more_cards_held_means_a_better_chance():
    two = [Card(Suit.HEARTS, Rank.FIVE), Card(Suit.HEARTS, Rank.SIX)]
    three = two + [Card(Suit.HEARTS, Rank.SEVEN)]
    model_two, hand_two = _model(two)
    model_three, hand_three = _model(three)
    assert np.all(model_three.runs_chance(hand_three, 1) >= model_two.runs_chance(hand_two, 1))
    assert (model_three.p_turns @ model_three.runs_chance(hand_three, 1)
            > model_two.p_turns @ model_two.runs_chance(hand_two, 1))


def test_a_card_with_no_copies_left_never_arrives():
    hand = [Card(Suit.HEARTS, Rank.FIVE), Card(Suit.HEARTS, Rank.FIVE)]
    model, _ = _model(hand)
    assert np.all(model.have_one[Suit.HEARTS, Rank.FIVE] == 0)


def test_a_card_held_for_one_meld_is_not_drawable_for_another():
    """Holding one 7 of Spades (in a set of 7s) leaves one copy to get for a run."""
    spades = [Card(Suit.SPADES, r) for r in (Rank.FIVE, Rank.SIX, Rank.EIGHT)]
    sevens = [Card(s, Rank.SEVEN) for s in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS)]
    model, _ = _model(spades + sevens)
    assert model.copies[Suit.SPADES, Rank.SEVEN] == 1


def test_a_card_added_in_a_look_ahead_is_no_longer_drawable():
    """A card the look-ahead hand gains (e.g. a stock draw) leaves one fewer copy unseen."""
    ctx = ctx_with_hand([Card(Suit.SPADES, Rank.FIVE)], round_idx=1)
    view = PlayerView(ctx, 0)
    hand = view.me.private_hand.copy()
    hand[Suit.HEARTS, Rank.NINE] += 1
    model = Availability(view, BeliefState(view), hand, np.ones((4, 13)))
    assert model.copies[Suit.HEARTS, Rank.NINE] == 1


# --- Run ends and the down opponent's threat ---

def test_open_run_ends_list_the_next_card_and_the_one_after():
    from availability import open_run_ends
    from game_context import TableRun
    ends = open_run_ends([TableRun(Suit.SPADES, Rank.FIVE, Rank.EIGHT)])
    assert ((Suit.SPADES, Rank.FOUR), (Suit.SPADES, Rank.THREE)) in ends
    assert ((Suit.SPADES, Rank.NINE), (Suit.SPADES, Rank.TEN)) in ends


def test_a_run_from_the_low_ace_has_only_a_high_end():
    from availability import open_run_ends
    from game_context import TableRun
    ends = open_run_ends([TableRun(Suit.HEARTS, 0, 3)])  # A-2-3-4
    assert ends == [((Suit.HEARTS, Rank.FIVE), (Suit.HEARTS, Rank.SIX))]


def test_poisson_at_least():
    from availability import poisson_at_least
    assert poisson_at_least(1.3, 0) == 1
    assert poisson_at_least(1.3, 1) == pytest.approx(1 - np.exp(-1.3))
    assert poisson_at_least(0.0, 1) == 0


def test_one_card_left_goes_out_if_the_draw_or_the_held_card_can_be_placed():
    from availability import down_opponent_threat
    k, mean = 0.3, 0.4
    expected = 1 - (1 - k) * np.exp(-mean)
    assert down_opponent_threat(1, k, mean, chain=0.0) == pytest.approx(expected)


def test_with_only_sets_on_the_table_two_cards_never_go_in_one_turn():
    from availability import down_opponent_threat
    assert down_opponent_threat(1, 0.3, 0.0, 0.0) == pytest.approx(0.3)
    assert down_opponent_threat(2, 0.3, 0.0, 0.0) == 0


def test_the_threat_falls_as_the_hand_grows_and_rises_with_unlocking():
    from availability import down_opponent_threat
    threats = [down_opponent_threat(h, 0.3, 0.5, 0.2) for h in range(1, 6)]
    assert threats == sorted(threats, reverse=True)
    assert down_opponent_threat(3, 0.3, 1.0, 0.2) > down_opponent_threat(3, 0.3, 0.2, 0.2)


def test_turns_left_counts_a_round_the_player_ended_as_lasting_at_least_that_long():
    from measure_availability import kaplan_meier
    # Ended by others after 0, 1 and 3 turns; the player went out themselves after 2
    p = kaplan_meier([(0, False), (1, False), (2, True), (3, False)])
    assert p[:4] == pytest.approx([0.25, 0.25, 0.0, 0.5])
    assert sum(p) == pytest.approx(1)
