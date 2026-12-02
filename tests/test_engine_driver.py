"""Tests for EngineDriver: advance(), decider() and apply(action), on both engines."""
import random

import pytest

from actions import Discard, EndTablePlay, GoDown, Pass, PickStock, Place, Wait
from cards import Card, Rank, Suit
from engine import JoeEngine as SlowEngine
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from tests.test_utils import check_meld_records

ENGINES = [pytest.param(FastEngine, id="fast_engine"), pytest.param(SlowEngine, id="engine")]


def new_game(engine_cls, num_players=4, seed=0):
    random.seed(seed)
    ctx = GameContext(num_players=num_players)
    engine = engine_cls(ctx)
    engine.advance()
    return ctx, engine


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_advance_reaches_the_first_pickup(engine_cls):
    ctx, engine = new_game(engine_cls)
    assert engine.decider() == ('pickup_decision', (ctx.dealer_idx + 1) % 4)
    assert len(ctx.players[0].hand_list) == 11


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_the_may_i_decision_belongs_to_the_player_offered_it(engine_cls):
    ctx, engine = new_game(engine_cls)
    active = ctx.active_player_idx
    engine.apply(PickStock())
    assert engine.decider() == ('may_i_decision', (active + 1) % 4)


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_apply_moves_on_to_the_next_decision(engine_cls):
    ctx, engine = new_game(engine_cls)
    first = ctx.active_player_idx
    engine.apply(PickStock())
    while engine.decider()[0] == 'may_i_decision':
        engine.apply(Pass())
    state, idx = engine.decider()
    if state == 'go_down_decision':
        engine.apply(Wait())
        state, idx = engine.decider()
    assert (state, idx) == ('discard_phase', first)

    card = ctx.players[first].hand_list[0]
    engine.apply(Discard(card.suit, card.rank))

    assert engine.decider() == ('pickup_decision', (first + 1) % 4)


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_apply_refuses_an_illegal_action_and_changes_nothing(engine_cls):
    ctx, engine = new_game(engine_cls)
    decision = engine.decider()
    hand = list(ctx.active_player.hand_list)
    card = hand[0]
    with pytest.raises(ValueError):
        engine.apply(Discard(card.suit, card.rank))  # not a pickup action
    assert engine.decider() == decision
    assert ctx.active_player.hand_list == hand


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_go_down_accepts_the_melds_in_any_order(engine_cls):
    ctx, engine = new_game(engine_cls)
    player = ctx.active_player
    player.hand_list.clear()
    player.private_hand.fill(0)
    player.receive_cards([Card(s, r) for r in (Rank.SEVEN, Rank.NINE)
                          for s in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS)]
                         + [Card(Suit.CLUBS, Rank.TWO)])
    engine.apply(PickStock())
    while engine.decider()[0] == 'may_i_decision':
        engine.apply(Pass())

    engine.apply(GoDown((('set', Rank.NINE), ('set', Rank.SEVEN))))

    assert player.is_down
    assert engine.decider()[0] == 'table_play_phase'


def play_simply(engine_cls, seed):
    """
    Plays a full game where each player goes down and places cards whenever
    possible, never calls a May-I, and otherwise picks at random.
    Returns the context and the finished engine.
    """
    ctx, engine = new_game(engine_cls, seed=seed)
    rng = random.Random(seed)
    while (decision := engine.decider()) is not None:
        state, idx = decision
        legal = ctx.legal_actions(idx, state)
        eager = [a for a in legal if isinstance(a, (GoDown, Place))]
        if eager:
            action = eager[0]
        elif state == 'table_play_phase':
            action = EndTablePlay()
        elif state == 'may_i_decision':
            action = Pass()
        else:
            action = rng.choice(legal)
        engine.apply(action)
        check_meld_records(ctx)
    return ctx, engine


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_apply_refuses_when_the_game_is_over(engine_cls):
    ctx, engine = play_simply(engine_cls, seed=0)
    assert engine.state_id == 'game_over'
    assert engine.decider() is None
    with pytest.raises(ValueError):
        engine.apply(PickStock())


def test_both_engines_play_identical_games_through_apply():
    fast_ctx, _ = play_simply(FastEngine, seed=3)
    slow_ctx, _ = play_simply(SlowEngine, seed=3)
    assert [p.score for p in fast_ctx.players] == [p.score for p in slow_ctx.players]


def _to_discard_with_a_twin(engine_cls):
    """A game at the active player's discard, holding both copies of the card they
    just drew from the stock: (ctx, engine, player, drawn card, the other copy)."""
    ctx, engine = new_game(engine_cls)
    first = ctx.active_player_idx
    drawn = ctx.deck[-1]
    twin = Card(drawn.suit, drawn.rank, 1 - drawn.deck_index)
    for p in ctx.players:                       # the twin moves into the player's hand
        if twin in p.hand_list:
            p.remove_card(twin.suit, twin.rank, twin)
    if twin in ctx.deck:
        ctx.deck.remove(twin)
    ctx.players[first].receive_cards([twin])
    engine.apply(PickStock())
    while engine.decider()[0] == 'may_i_decision':
        engine.apply(Pass())
    if engine.decider()[0] == 'go_down_decision':
        engine.apply(Wait())
    assert engine.decider() == ('discard_phase', first)
    return ctx, engine, first, drawn, twin


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_a_discard_by_face_throws_back_the_drawn_copy(engine_cls):
    ctx, engine, first, drawn, twin = _to_discard_with_a_twin(engine_cls)
    if twin in ctx.discard_pile:
        pytest.skip("the twin was the up card")
    engine.apply(Discard(drawn.suit, drawn.rank))
    assert ctx.discard_pile[-1].id == drawn.id
    assert ctx.top_discard_thrown_back
    assert twin in ctx.players[first].hand_list


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_discarding_the_other_copy_by_id_is_not_thrown_back(engine_cls):
    ctx, engine, first, drawn, twin = _to_discard_with_a_twin(engine_cls)
    engine.apply(Discard(drawn.suit, drawn.rank), card_id=twin.id)
    assert ctx.discard_pile[-1].id == twin.id
    assert not ctx.top_discard_thrown_back
    assert drawn in ctx.players[first].hand_list


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_a_discard_of_a_card_not_held_is_refused(engine_cls):
    ctx, engine, first, drawn, twin = _to_discard_with_a_twin(engine_cls)
    held = ctx.players[first].hand_list[0]
    with pytest.raises(ValueError):
        engine.apply(Discard(held.suit, held.rank), card_id=(held.id + 7) % 104)
    assert engine.decider() == ('discard_phase', first)
