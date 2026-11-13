"""
Rules-compliance tests: each test states a rule from rules.md and checks the
engine obeys it.

Most tests use only public behaviour (going down, the legal actions,
engine transitions, card movement) rather than the internal table
representation, so they keep working if that representation changes. The
stalemate tests build closed tables directly, as that is far shorter.

A deviation found before it can be fixed gets its test marked
pytest.mark.xfail(strict=True): once fixed, strict mode reports the
unexpected pass, so the fix must also remove the marker.
"""
import random

import pytest

from actions import CallMayI, Destination, Discard, GoDown, Pass, PickStock, Place, Wait
from cards import Card, Rank, Suit
from engine import JoeEngine as SlowEngine
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from melds import find_all_melds
from player_view import PlayerView
from tensors import add_card
from tests.test_utils import (
    add_to_set,
    check_meld_records,
    ctx_with_hand,
    put_run,
    put_set,
    verify_mass_integrity,
)

ENGINES = [pytest.param(FastEngine, id="fast_engine"), pytest.param(SlowEngine, id="engine")]

S, H, C, D = Suit.SPADES, Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS
A, K, Q, J = Rank.ACE, Rank.KING, Rank.QUEEN, Rank.JACK


def run(suit, *ranks):
    return [Card(suit, r) for r in ranks]


def ranks(lo, hi):
    """Rank range by face value, e.g. ranks(3, 6) -> THREE..SIX."""
    return [Rank(v - 1) for v in range(lo, hi + 1)]


# A set of 9s in non-spade suits, used to fill a round objective that needs a set.
FILLER_SET_OF_9S = [Card(H, Rank.NINE), Card(C, Rank.NINE), Card(D, Rank.NINE)]


def table_with(melds_hand, round_idx):
    """
    Lays melds on the table the legitimate way: player 0 holds exactly the
    objective cards for `round_idx` and goes down with them.
    """
    ctx = GameContext(num_players=4)
    ctx.current_round_idx = round_idx
    player = ctx.players[0]
    player.hand_list.clear()
    player.private_hand.fill(0)
    player.receive_cards(melds_hand)

    assert ctx.check_hand_objective(0), "test setup: hand does not meet the objective"
    player.is_down = True
    ctx.go_down(0)
    assert player.hand_list == [], "test setup: going down did not lay every card"
    return ctx


def offered_destinations(ctx, card, player_idx=0):
    """The destinations the engine offers for `card` (as a legal Place action)."""
    player = ctx.players[player_idx]
    player.receive_cards([card])
    legal = ctx.legal_actions(player_idx, "table_play_phase")
    player.remove_card(int(card.suit), int(card.rank))
    return {a.destination for a in legal
            if isinstance(a, Place) and (a.suit, a.rank) == (card.suit, card.rank)}


def can_place(ctx, card, player_idx=0):
    """True if the engine offers `card` as a legal table play anywhere."""
    return bool(offered_destinations(ctx, card, player_idx))


def place(ctx, card, destination, player_idx=0):
    """Places `card` from the player's hand at `destination`, as the engine would."""
    player = ctx.players[player_idx]
    player.receive_cards([card])
    ctx.execute_table_play(player_idx, len(player.hand_list) - 1, destination)



# ---------------------------------------------------------------------------
# Section 6: Placing Key Cards
# ---------------------------------------------------------------------------

def table_with_spade_run_3_to_6():
    # Round 2 [3, 4]: one set (the filler 9s) and the run ♠3-4-5-6.
    return table_with(run(S, *ranks(3, 6)) + FILLER_SET_OF_9S, round_idx=1)


@pytest.mark.parametrize("card", [Card(S, Rank.TWO), Card(S, Rank.SEVEN)], ids=str)
def test_run_accepts_cards_at_either_end(card):
    ctx = table_with_spade_run_3_to_6()
    assert can_place(ctx, card)


@pytest.mark.parametrize(
    "card",
    [
        pytest.param(Card(S, Rank.FOUR), id="4♠ (middle)"),
        pytest.param(Card(S, Rank.FIVE), id="5♠ (middle)"),
        pytest.param(Card(S, Rank.THREE), id="3♠ (duplicate of low end)"),
        pytest.param(Card(S, Rank.SIX), id="6♠ (duplicate of high end)"),
    ],
)
def test_run_rejects_cards_that_do_not_extend_an_end(card):
    ctx = table_with_spade_run_3_to_6()
    assert not can_place(ctx, card)


def test_run_rejects_other_suits():
    ctx = table_with_spade_run_3_to_6()
    assert not can_place(ctx, Card(H, Rank.SEVEN))


def table_with_high_ace_run():
    # ♠J-Q-K-A
    return table_with(run(S, J, Q, K, A) + FILLER_SET_OF_9S, round_idx=1)


def test_high_ace_run_takes_the_ten():
    assert can_place(table_with_high_ace_run(), Card(S, Rank.TEN))


def test_high_ace_run_does_not_wrap_to_two():
    assert not can_place(table_with_high_ace_run(), Card(S, Rank.TWO))


@pytest.mark.parametrize("card", [Card(S, A), Card(S, K)], ids=str)
def test_high_ace_run_rejects_duplicates(card):
    assert not can_place(table_with_high_ace_run(), card)


def table_with_low_ace_run():
    # ♠A-2-3-4
    return table_with(run(S, A, *ranks(2, 4)) + FILLER_SET_OF_9S, round_idx=1)


def test_low_ace_run_takes_the_five():
    assert can_place(table_with_low_ace_run(), Card(S, Rank.FIVE))


def test_low_ace_run_does_not_wrap_to_king():
    assert not can_place(table_with_low_ace_run(), Card(S, K))


def test_low_ace_run_rejects_a_second_ace():
    assert not can_place(table_with_low_ace_run(), Card(S, A))


def test_ace_extends_king_end_while_a_low_ace_run_is_also_on_the_table():
    # Round 3 [4, 4]: ♠A-2-3-4 and ♠10-J-Q-K.
    ctx = table_with(run(S, A, *ranks(2, 4)) + run(S, *ranks(10, 10), J, Q, K), round_idx=2)
    assert can_place(ctx, Card(S, A))


def test_set_accepts_any_card_of_its_rank():
    # Round 1 [3, 3]: 7s and 9s.
    ctx = table_with(
        [Card(S, Rank.SEVEN), Card(H, Rank.SEVEN), Card(C, Rank.SEVEN)] + FILLER_SET_OF_9S,
        round_idx=0,
    )
    assert can_place(ctx, Card(D, Rank.SEVEN))
    assert can_place(ctx, Card(S, Rank.SEVEN))  # duplicates are fine in a set
    assert not can_place(ctx, Card(D, Rank.EIGHT))


# ---------------------------------------------------------------------------
# Section 6: the player chooses where a Key Card goes
# ---------------------------------------------------------------------------

def table_with_7s_and_spade_run_3_to_6():
    # Round 2 [3, 4]: a set of 7s (no spade) and ♠3-4-5-6.
    sevens = [Card(H, Rank.SEVEN), Card(C, Rank.SEVEN), Card(D, Rank.SEVEN)]
    return table_with(run(S, *ranks(3, 6)) + sevens, round_idx=1)


def test_card_fitting_a_set_and_a_run_offers_both():
    ctx = table_with_7s_and_spade_run_3_to_6()
    assert offered_destinations(ctx, Card(S, Rank.SEVEN)) == {Destination.ON_SET, Destination.RUN_HIGH_END}


def test_placing_on_the_run_extends_the_run():
    ctx = table_with_7s_and_spade_run_3_to_6()
    place(ctx, Card(S, Rank.SEVEN), Destination.RUN_HIGH_END)
    assert can_place(ctx, Card(S, Rank.EIGHT))


def test_placing_on_the_set_leaves_the_run_unchanged():
    ctx = table_with_7s_and_spade_run_3_to_6()
    place(ctx, Card(S, Rank.SEVEN), Destination.ON_SET)
    assert not can_place(ctx, Card(S, Rank.EIGHT))
    assert can_place(ctx, Card(S, Rank.SEVEN))  # the run's high end is still open


def table_with_gap_between_runs():
    # Round 3 [4, 4]: ♠2-3-4-5 and ♠7-8-9-10, with a one-card gap at ♠6.
    return table_with(run(S, *ranks(2, 5)) + run(S, *ranks(7, 10)), round_idx=2)


def test_card_in_a_one_card_gap_offers_both_run_ends():
    ctx = table_with_gap_between_runs()
    assert offered_destinations(ctx, Card(S, Rank.SIX)) == {Destination.RUN_LOW_END, Destination.RUN_HIGH_END}


def test_gap_card_on_the_lower_run_opens_the_seven():
    ctx = table_with_gap_between_runs()
    place(ctx, Card(S, Rank.SIX), Destination.RUN_HIGH_END)  # ♠2-6
    assert can_place(ctx, Card(S, Rank.SEVEN))
    assert not can_place(ctx, Card(S, Rank.FIVE))


def test_gap_card_on_the_upper_run_opens_the_five():
    ctx = table_with_gap_between_runs()
    place(ctx, Card(S, Rank.SIX), Destination.RUN_LOW_END)  # ♠6-10
    assert can_place(ctx, Card(S, Rank.FIVE))
    assert not can_place(ctx, Card(S, Rank.SEVEN))


def test_ace_offers_whichever_run_end_it_fits():
    # ♠A-2-3-4 and ♠10-J-Q-K: the second Ace only fits above the King.
    ctx = table_with(run(S, A, *ranks(2, 4)) + run(S, *ranks(10, 10), J, Q, K), round_idx=2)
    assert offered_destinations(ctx, Card(S, A)) == {Destination.RUN_HIGH_END}


def test_placing_at_an_illegal_destination_is_refused():
    ctx = table_with_spade_run_3_to_6()
    with pytest.raises(ValueError):
        place(ctx, Card(S, Rank.SEVEN), Destination.RUN_LOW_END)


# ---------------------------------------------------------------------------
# Meld records: each meld on the table keeps its cards and who laid it
# ---------------------------------------------------------------------------

def test_going_down_records_each_meld_with_its_cards_and_owner():
    ctx = table_with(run(S, *ranks(3, 6)) + FILLER_SET_OF_9S, round_idx=1)
    [spade_run] = ctx.runs_on_table
    [nines] = ctx.sets_on_table
    assert (spade_run.suit, spade_run.low, spade_run.high, spade_run.owner) == (S, 2, 5, 0)
    assert [str(c) for c in spade_run.cards] == ['3♠', '4♠', '5♠', '6♠']
    assert (nines.rank, nines.owner, len(nines.cards)) == (Rank.NINE, 0, 3)
    check_meld_records(ctx)


def test_placed_cards_join_the_right_end_or_set():
    ctx = table_with_gap_between_runs()  # ♠2-5 and ♠7-10
    place(ctx, Card(S, Rank.SIX), Destination.RUN_LOW_END)   # onto ♠7-10
    place(ctx, Card(S, Rank.ACE), Destination.RUN_LOW_END)   # onto ♠2-5
    low_run, high_run = ctx.runs_on_table
    assert [str(c) for c in low_run.cards] == ['A♠', '2♠', '3♠', '4♠', '5♠']
    assert [str(c) for c in high_run.cards] == ['6♠', '7♠', '8♠', '9♠', 'T♠']
    check_meld_records(ctx)


def test_a_card_placed_on_a_set_joins_that_set():
    ctx = table_with_7s_and_spade_run_3_to_6()
    place(ctx, Card(S, Rank.SEVEN), Destination.ON_SET)
    [sevens] = ctx.sets_on_table
    assert len(sevens.cards) == 4
    check_meld_records(ctx)


# ---------------------------------------------------------------------------
# Section 6: the player chooses which melds to go down with
# ---------------------------------------------------------------------------

def three_of(rank, suits=(S, H, D)):
    return [Card(suit, rank) for suit in suits]




SEVENS_NINES_QUEENS = three_of(Rank.SEVEN) + three_of(Rank.NINE) + three_of(Q)


def test_find_all_melds_lists_each_way_to_go_down_once():
    ctx = ctx_with_hand(SEVENS_NINES_QUEENS, round_idx=0)  # [3, 3]
    options = find_all_melds(ctx.players[0].private_hand, 2, 0)
    assert sorted(options) == sorted([
        (('set', Rank.SEVEN), ('set', Rank.NINE)),
        (('set', Rank.SEVEN), ('set', Q)),
        (('set', Rank.NINE), ('set', Q)),
    ])


def test_go_down_lays_the_chosen_sets():
    ctx = ctx_with_hand(SEVENS_NINES_QUEENS, round_idx=0)
    ctx.go_down(0, [('set', Rank.NINE), ('set', Q)])

    assert sorted(int(c.rank) for c in ctx.players[0].hand_list) == [Rank.SEVEN] * 3
    assert can_place(ctx, Card(C, Rank.NINE))
    assert not can_place(ctx, Card(C, Rank.SEVEN))


def test_go_down_lays_the_chosen_ace_high_run():
    # ♠A-2-3-4 or ♠J-Q-K-A from a single Ace; the player picks J-Q-K-A.
    hand = run(S, A, *ranks(2, 4), J, Q, K) + FILLER_SET_OF_9S
    ctx = ctx_with_hand(hand, round_idx=1)  # [3, 4]
    ctx.go_down(0, [('set', Rank.NINE), ('run', S, 10)])

    assert sorted(int(c.rank) for c in ctx.players[0].hand_list) == [Rank.TWO, Rank.THREE,
                                                                       Rank.FOUR]
    assert can_place(ctx, Card(S, Rank.TEN))
    assert not can_place(ctx, Card(S, Rank.FIVE))


def test_go_down_lets_a_set_and_run_share_a_rank_in_any_order():
    # ♠7 must go in the run; the set of 7s uses the other three.
    hand = run(S, *ranks(4, 7)) + three_of(Rank.SEVEN, (H, C, D))
    ctx = ctx_with_hand(hand, round_idx=1)
    ctx.go_down(0, [('set', Rank.SEVEN), ('run', S, 3)])
    assert ctx.players[0].hand_list == []


@pytest.mark.parametrize("melds", [
    pytest.param([('set', Rank.NINE)], id="too few melds"),
    pytest.param([('set', Rank.NINE), ('set', Q), ('set', Rank.SEVEN)], id="too many melds"),
    pytest.param([('set', Rank.NINE), ('set', K)], id="cards not held"),
    pytest.param([('set', Rank.NINE), ('run', S, 3)], id="wrong kind of meld"),
])
def test_go_down_refuses_an_invalid_choice_and_changes_nothing(melds):
    ctx = ctx_with_hand(SEVENS_NINES_QUEENS, round_idx=0)
    with pytest.raises(ValueError):
        ctx.go_down(0, melds)
    assert len(ctx.players[0].hand_list) == 9
    assert not ctx.players[0].is_down
    assert ctx.table_sets.sum() == 0 and ctx.runs_on_table == []


def reach_go_down_decision(engine_cls):
    """First turn of round 1 [3, 3], with the active player holding 7s, 9s and Queens."""
    ctx, engine = start_first_turn(engine_cls)
    player = ctx.active_player
    player.hand_list.clear()
    player.private_hand.fill(0)
    player.receive_cards(SEVENS_NINES_QUEENS + [Card(C, Rank.TWO), Card(C, Rank.FIVE)])
    engine.apply(PickStock())
    may_i_offers(ctx, engine)
    assert engine.state_id == "go_down_decision"
    return ctx, engine


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_engine_goes_down_with_the_chosen_melds(engine_cls):
    ctx, engine = reach_go_down_decision(engine_cls)
    engine.apply(GoDown((('set', Rank.SEVEN), ('set', Q))))

    assert engine.state_id == "table_play_phase"
    assert ctx.active_player.is_down
    assert ctx.table_sets[:, Rank.SEVEN].sum() == 3
    assert ctx.table_sets[:, Q].sum() == 3
    assert ctx.table_sets[:, Rank.NINE].sum() == 0


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_engine_refuses_an_invalid_go_down_choice(engine_cls):
    ctx, engine = reach_go_down_decision(engine_cls)
    with pytest.raises(ValueError):
        engine.apply(GoDown((('set', K), ('set', Q))))
    assert not ctx.active_player.is_down


# ---------------------------------------------------------------------------
# auto_place_cards (used by ProbabilisticAgent's go-down look-ahead)
# ---------------------------------------------------------------------------

def table_with_spade_run_9_to_q():
    return table_with(run(S, *ranks(9, 9), Rank.TEN, J, Q) + FILLER_SET_OF_9S, round_idx=1)


def test_auto_place_cards_conserves_cards():
    ctx = table_with_spade_run_9_to_q()
    ctx.players[0].receive_cards([Card(S, K)])
    before = verify_mass_integrity(ctx=ctx, test_case=_Asserter())

    ctx.auto_place_cards(0)

    assert ctx.players[0].hand_list == []
    assert verify_mass_integrity(ctx=ctx, test_case=_Asserter()) == before


def test_auto_place_cards_places_cards_unlocked_by_earlier_placements():
    # ♠8 only fits after ♠7 is placed; hand order puts ♠8 first.
    ctx = table_with_spade_run_3_to_6()
    ctx.players[0].receive_cards([Card(S, Rank.EIGHT), Card(S, Rank.SEVEN)])

    ctx.auto_place_cards(0)

    assert ctx.players[0].hand_list == []


class _Asserter:
    """Minimal stand-in for unittest.TestCase so verify_mass_integrity works in pytest."""

    def assertEqual(self, first, second, msg=None):
        assert first == second, msg


# ---------------------------------------------------------------------------
# Section 2: Setup & the deal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_cls", ENGINES)
def test_player_after_dealer_takes_first_turn(engine_cls):
    ctx = GameContext(num_players=4)
    engine = engine_cls(ctx)
    engine.advance()
    assert engine.decider() == ('pickup_decision', (ctx.dealer_idx + 1) % 4)


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_first_dealer_is_random(engine_cls):
    first_dealers = set()
    for seed in range(40):
        random.seed(seed)
        ctx = GameContext(num_players=4)
        engine_cls(ctx).start_game()
        first_dealers.add(ctx.dealer_idx)
    assert first_dealers == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# Section 5: May-I
# ---------------------------------------------------------------------------

def start_first_turn(engine_cls, num_players=4, seed=1234):
    random.seed(seed)
    ctx = GameContext(num_players=num_players)
    engine = engine_cls(ctx)
    engine.advance()
    return ctx, engine


def may_i_offers(ctx, engine):
    """Everyone passes; returns the order in which players were offered the May-I."""
    offered = []
    while engine.state_id == "may_i_decision":
        offered.append(ctx.may_i_target_idx)
        engine.apply(Pass())
    return offered


@pytest.mark.parametrize("num_players", [3, 4])
@pytest.mark.parametrize("engine_cls", ENGINES)
def test_opening_upcard_is_offered_to_everyone_but_the_active_player(engine_cls, num_players):
    ctx, engine = start_first_turn(engine_cls, num_players)
    active = ctx.active_player_idx

    engine.apply(PickStock())

    expected = [(active + i) % num_players for i in range(1, num_players)]
    assert may_i_offers(ctx, engine) == expected


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_may_i_is_not_offered_to_the_discarder(engine_cls):
    ctx, engine = start_first_turn(engine_cls)
    # Play out the first turn so the next top discard has a known discarder.
    first = ctx.active_player_idx
    engine.apply(PickStock())
    may_i_offers(ctx, engine)
    if engine.state_id == "go_down_decision":
        engine.apply(Wait())
    card = ctx.active_player.hand_list[0]
    engine.apply(Discard(card.suit, card.rank))
    assert ctx.active_player_idx == (first + 1) % 4

    engine.apply(PickStock())

    offered = may_i_offers(ctx, engine)
    assert first not in offered
    assert ctx.active_player_idx not in offered


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_may_i_is_not_offered_to_players_who_are_down_or_out_of_may_is(engine_cls):
    ctx, engine = start_first_turn(engine_cls)
    active = ctx.active_player_idx
    down, used_up = (active + 1) % 4, (active + 2) % 4
    ctx.players[down].is_down = True
    ctx.players[used_up].may_is_used = 3

    engine.apply(PickStock())

    offered = may_i_offers(ctx, engine)
    assert down not in offered
    assert used_up not in offered


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_may_i_caller_takes_discard_plus_one_stock_card(engine_cls):
    ctx, engine = start_first_turn(engine_cls)
    caller = ctx.players[(ctx.active_player_idx + 1) % 4]
    target = ctx.discard_pile[-1]
    hand_before = list(caller.hand_list)

    engine.apply(PickStock())
    engine.apply(CallMayI())

    new_cards = [c for c in caller.hand_list if not any(c is b for b in hand_before)]
    assert len(new_cards) == 2
    assert any(c is target for c in new_cards)
    assert caller.may_is_used == 1


# ---------------------------------------------------------------------------
# Section 6: going out ends the round immediately
# ---------------------------------------------------------------------------

def rig_turn(engine_cls, hand, stock_top, down=False):
    """First turn: the active player holds `hand` and will draw `stock_top`."""
    ctx, engine = start_first_turn(engine_cls)
    player = ctx.active_player
    player.hand_list.clear()
    player.private_hand.fill(0)
    player.receive_cards(hand)
    player.is_down = down
    ctx.deck.append(stock_top)
    engine.apply(PickStock())
    may_i_offers(ctx, engine)
    return ctx, engine


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_placing_the_last_card_ends_the_round_at_once(engine_cls):
    ctx, engine = rig_turn(engine_cls, [Card(C, Rank.SEVEN, 1)], Card(D, Rank.SEVEN, 1),
                           down=True)
    put_set(ctx, Rank.SEVEN, (S, H, C))
    engine.apply(Place(C, Rank.SEVEN, Destination.ON_SET))
    assert ctx.current_round_idx == 0

    engine.apply(Place(D, Rank.SEVEN, Destination.ON_SET))  # last card

    assert ctx.last_round_result == 'out'
    assert ctx.current_round_idx == 1


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_going_down_with_every_card_ends_the_round_at_once(engine_cls):
    hand = three_of(Rank.SEVEN) + [Card(S, Rank.NINE), Card(H, Rank.NINE)]
    ctx, engine = rig_turn(engine_cls, hand, Card(D, Rank.NINE))

    engine.apply(GoDown((('set', Rank.SEVEN), ('set', Rank.NINE))))

    assert ctx.last_round_result == 'out'
    assert ctx.current_round_idx == 1


# ---------------------------------------------------------------------------
# Section 7: Stock exhaustion
# ---------------------------------------------------------------------------

def rig_stock_and_discards(ctx, stock_card, discards):
    """Replaces the stock and discard pile; other players are made ineligible to May-I."""
    ctx.deck = [stock_card]
    ctx.discard_pile = list(discards)
    ctx.dead_cards.fill(0)
    for card in discards[:-1]:
        add_card(ctx.dead_cards, int(card.suit), int(card.rank))


def fresh_cards(n):
    """Distinct card objects to track by identity."""
    return [Card(S, Rank(i), deck_index=1) for i in range(n)]


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_stock_is_rebuilt_straight_after_the_draw_that_empties_it(engine_cls):
    ctx, engine = start_first_turn(engine_cls)
    last_stock, a, b, top = fresh_cards(4)
    rig_stock_and_discards(ctx, last_stock, [a, b, top])
    for i, p in enumerate(ctx.players):
        if i != ctx.active_player_idx:
            p.is_down = True  # nobody can May-I

    engine.apply(PickStock())

    assert any(c is last_stock for c in ctx.active_player.hand_list)
    assert ctx.discard_pile == [top]
    assert sorted(c.id for c in ctx.deck) == sorted([a.id, b.id])


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_may_i_caller_takes_the_last_stock_card(engine_cls):
    """The worked example in rules.md Section 7."""
    ctx, engine = start_first_turn(engine_cls)
    last_stock, a, b, c, target = fresh_cards(5)
    rig_stock_and_discards(ctx, last_stock, [a, b, c, target])
    active = ctx.active_player
    caller = ctx.players[(ctx.active_player_idx + 1) % 4]

    engine.apply(PickStock())
    engine.apply(CallMayI())

    assert any(x is target for x in caller.hand_list)
    assert any(x is last_stock for x in caller.hand_list)
    # Stock rebuilt from [a, b]; c stays as the discard. The active player draws a or b.
    assert ctx.discard_pile == [c]
    assert any(x is a or x is b for x in active.hand_list)
    assert len(ctx.deck) == 1
    # c was exposed by the May-I, so it stays buried until the active player covers it.
    assert ctx.dead_cards[:, :13].sum() == 1
    assert ctx.dead_cards[int(c.suit), int(c.rank)] == 1


# ---------------------------------------------------------------------------
# Section 8: Stalemate
# ---------------------------------------------------------------------------

def nearly_closed_table(num_players=4):
    """
    Everyone is down. On the table: a set of 2s (all 8), a set of 7s missing one ♣7,
    and the run ♥3-4-5-6, whose ends (♥2, ♥7) are both fully used by the sets.
    Only the missing ♣7 can still be placed.
    """
    ctx = GameContext(num_players=num_players)
    for p in ctx.players:
        p.hand_list.clear()
        p.private_hand.fill(0)
        p.is_down = True
    put_set(ctx, Rank.TWO, (S, S, H, H, C, C, D, D))
    put_set(ctx, Rank.SEVEN, (S, S, H, H, C, D, D))
    put_run(ctx, H, Rank.THREE, Rank.SIX)
    return ctx


def test_table_with_a_placeable_card_left_is_not_closed():
    ctx = nearly_closed_table()
    assert not ctx.table_is_closed()
    assert not ctx.is_stalemate()


def test_runs_blocked_by_full_sets_close_the_table():
    ctx = nearly_closed_table()
    add_to_set(ctx, Rank.SEVEN, C)
    assert ctx.table_is_closed()
    assert ctx.is_stalemate()


def test_runs_ending_in_aces_are_closed():
    ctx = GameContext(num_players=3)
    for p in ctx.players:
        p.is_down = True
    put_run(ctx, S, 0, 13)  # ♠A-2-...-K-A
    assert ctx.is_stalemate()


def test_no_stalemate_while_a_player_is_not_down():
    ctx = nearly_closed_table()
    add_to_set(ctx, Rank.SEVEN, C)
    ctx.players[2].is_down = False
    assert not ctx.is_stalemate()


def test_going_out_is_never_a_stalemate_even_if_it_closes_the_table():
    ctx = nearly_closed_table()
    add_to_set(ctx, Rank.SEVEN, C)
    ctx.players[1].receive_cards([Card(S, K)])  # player 0 has no cards: they went out
    ctx.calculate_scores()
    assert ctx.last_round_result == 'out'
    assert ctx.players[1].score == 10


def rig_nearly_closed_table_turn(ctx):
    """The active player holds the last placeable card (♣7) and a King; others hold a King."""
    for p in ctx.players:
        p.receive_cards([Card(S, K)])
    ctx.active_player.receive_cards([Card(C, Rank.SEVEN)])
    ctx.deck[:] = [Card(D, Q), Card(D, Q)]  # the active player draws a Queen (not placeable)


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_stalemate_ends_the_round_at_once_with_no_scores(engine_cls):
    ctx, engine = start_first_turn(engine_cls)
    closed = nearly_closed_table()
    ctx.table_sets, ctx.table_runs = closed.table_sets, closed.table_runs
    ctx.sets_on_table, ctx.runs_on_table = closed.sets_on_table, closed.runs_on_table
    for p in ctx.players:
        p.hand_list.clear()
        p.private_hand.fill(0)
        p.is_down = True
    rig_nearly_closed_table_turn(ctx)

    engine.apply(PickStock())  # nobody can May-I: everyone is down
    assert engine.state_id == "table_play_phase"
    engine.apply(Place(C, Rank.SEVEN, Destination.ON_SET))

    assert ctx.last_round_result == 'stalemate'
    assert ctx.current_round_idx == 1
    assert [p.score for p in ctx.players] == [0] * 4


# ---------------------------------------------------------------------------
# Round cap (engine safety net, not a rule)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_cls", ENGINES)
def test_round_cap_ends_the_round_after_max_turns_circuits(engine_cls):
    from agents import HeuristicAgent

    ctx, engine = start_first_turn(engine_cls)
    ctx.config.max_turns = 1
    agents = [HeuristicAgent(random_seed=i) for i in range(4)]
    while ctx.current_round_idx == 0:
        state, idx = engine.decider()
        engine.apply(agents[idx].select_action(state, PlayerView(ctx, idx), ctx.legal_actions(idx, state)))

    assert ctx.last_round_result == 'cap'
    assert all(p.score > 0 for p in ctx.players)  # scored normally
