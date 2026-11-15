"""Tests for the counting-only belief tensor (belief_state.py)."""
import numpy as np
import pytest

from agents import HeuristicAgent
from belief_state import BeliefState
from cards import Card, Rank, Suit
from engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView
from tests.test_utils import ctx_with_hand, put_set


def _place_sizes(ctx):
    """The true number of cards in every place: each hand, stock, discard pile, table."""
    table = int((ctx.table_sets + ctx.table_runs)[:, :13].sum())
    return ([len(p.hand_list) for p in ctx.players]
            + [len(ctx.deck), len(ctx.discard_pile), table])


@pytest.mark.parametrize('seed', [0, 1])
def test_conservation_holds_at_every_decision(seed):
    """Each card's copies sum to 2 and each place sums to its size, for every viewer."""
    agents = [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(4)]
    ctx = GameContext(num_players=4, seed=seed)
    engine = JoeEngine(ctx)
    engine.advance()
    while (decision := engine.decider()) is not None:
        state_id, active = decision
        for viewer in range(4):
            belief = BeliefState(PlayerView(ctx, viewer))
            assert np.allclose(belief.layers[:, :, :13].sum(axis=0), 2)
            assert np.allclose([belief.place_size(p) for p in range(7)], _place_sizes(ctx))
            assert belief.layers.min() >= 0 and belief.layers.max() <= 2
            assert np.array_equal(belief.layers[:, :, 0], belief.layers[:, :, 13])
        engine.apply(agents[active].select_action(state_id, PlayerView(ctx, active),
                                                  ctx.legal_actions(active, state_id)))


def test_seen_cards_are_placed_exactly():
    hand = [Card(Suit.HEARTS, Rank.SEVEN), Card(Suit.SPADES, Rank.KING)]
    ctx = ctx_with_hand(hand, discard_top=Card(Suit.CLUBS, Rank.FOUR))
    put_set(ctx, Rank.NINE, [Suit.HEARTS, Suit.SPADES, Suit.DIAMONDS])
    belief = BeliefState(PlayerView(ctx, 0))

    assert belief.expected(0)[Suit.HEARTS, Rank.SEVEN] == 1
    assert belief.expected(belief.discard)[Suit.CLUBS, Rank.FOUR] == 1
    assert belief.expected(belief.table)[Suit.SPADES, Rank.NINE] == 1
    # The other 7 of Hearts is unseen: shared between opponents and the stock
    others = [belief.expected(p)[Suit.HEARTS, Rank.SEVEN] for p in (1, 2, 3, belief.stock)]
    assert sum(others) == pytest.approx(1) and min(others) >= 0


def test_unseen_copies_are_shared_in_proportion_to_hidden_cards():
    ctx = GameContext(num_players=4, seed=3)
    ctx.choose_first_dealer()
    ctx.execute_deal()
    belief = BeliefState(PlayerView(ctx, 0))
    total = sum(belief.hidden_slots.values())
    for place, slots in belief.hidden_slots.items():
        assert belief.place_size(place) == pytest.approx(slots)
        assert slots / total == pytest.approx(
            belief.expected(place)[:, :13].sum() / belief.unseen[:, :13].sum())


def test_an_opponents_pickup_is_known_until_discarded():
    ctx = GameContext(num_players=4, seed=3)
    ctx.choose_first_dealer()
    ctx.execute_deal()
    card = ctx.players[1].hand_list[0]
    suit, rank = int(card.suit), int(card.rank)
    ctx.player_pickup_counts[1, suit, rank] += 1  # as if player 1 had picked it up
    belief = BeliefState(PlayerView(ctx, 0))
    assert belief.known_held(1)[suit, rank] == 1
    assert belief.expected(1)[suit, rank] >= 1
    assert belief.expected(2)[suit, rank] < 1

    ctx.player_discard_counts[1, suit, rank] += 1  # ...and later discarded it
    assert BeliefState(PlayerView(ctx, 0)).known_held(1)[suit, rank] == 0


def test_available_counts_a_takeable_top_discard_and_a_hypothetical_hand():
    hand = [Card(Suit.HEARTS, Rank.SEVEN)]
    ctx = ctx_with_hand(hand, discard_top=Card(Suit.CLUBS, Rank.FOUR))
    belief = BeliefState(PlayerView(ctx, 0))
    assert belief.available()[Suit.CLUBS, Rank.FOUR] == 2  # the top discard can be taken
    assert belief.available()[Suit.HEARTS, Rank.SEVEN] == 1
    assert belief.available(np.zeros((4, 14), dtype=np.int8))[Suit.HEARTS, Rank.SEVEN] == 2


# --- The questions the availability model asks ---

def _dealt_belief(seed=3):
    ctx = GameContext(num_players=4, seed=seed)
    ctx.choose_first_dealer()
    ctx.execute_deal()
    return BeliefState(PlayerView(ctx, 0))


def test_locate_shares_the_unseen_copies_over_hidden_places():
    belief = _dealt_belief()
    unseen = belief.unseen[:, :13].astype(float)
    where = belief.locate(unseen)
    assert set(where) == set(belief.hidden_slots)
    assert np.allclose(sum(where.values()), unseen)
    # Counting only: the same as the opponents' and stock's expected unseen copies
    assert np.allclose(where[belief.stock], belief.expected(belief.stock)[:, :13])


def test_counting_only_assumes_no_behaviour():
    belief = _dealt_belief()
    assert belief.let_go(1) == 1.0
    assert belief.take_chance(1, 0.25) == 0.25
    assert belief.may_i_chance(2, 0.1) == 0.1


def test_counting_only_cannot_tell_the_stock_from_opponents_cards():
    belief = _dealt_belief()
    assert np.array_equal(belief.drawable(), belief.available())
