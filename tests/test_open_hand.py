"""Tests for the experiment-only truth belief and OpenHandAgent (open_hand.py)."""
import numpy as np
import pytest

from agents import HeuristicAgent
from engine import JoeEngine
from game_context import GameContext
from open_hand import OpenHandAgent, TruthBelief, _counts
from player_view import PlayerView


def _decisions(seed, agents):
    ctx = GameContext(num_players=4, seed=seed)
    engine = JoeEngine(ctx)
    engine.advance()
    while (decision := engine.decider()) is not None:
        state_id, active = decision
        yield ctx
        engine.apply(agents[active].select_action(state_id, PlayerView(ctx, active),
                                                  ctx.legal_actions(active, state_id)))


@pytest.mark.parametrize('seed', [0, 1])
def test_the_truth_places_every_unseen_card(seed):
    agents = [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(4)]
    for n, ctx in enumerate(_decisions(seed, agents)):
        if n % 7:
            continue
        view = PlayerView(ctx, 0)
        belief = TruthBelief(view, ctx)
        unseen = belief.unseen[:, :13].astype(float)
        where = belief.locate(unseen)
        assert np.allclose(sum(where.values()), unseen)
        for i in (1, 2, 3):
            assert np.array_equal(belief.known_held(i), ctx.players[i].private_hand)
            # an opponent never gets more of a card than they really hold
            assert np.all(where[i] <= ctx.players[i].private_hand[:, :13] + 1e-9)
        assert np.allclose(where[belief.stock], _counts(ctx.deck)[:, :13]
                           * (unseen > 0))


def test_a_stock_draw_can_only_be_a_card_in_the_stock_or_the_top_discard():
    agents = [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(4)]
    ctx = next(_decisions(0, agents))
    belief = TruthBelief(PlayerView(ctx, 0), ctx)
    top = ctx.discard_pile[-1]
    expected = _counts(ctx.deck)
    expected[int(top.suit), int(top.rank) % 13] += 1
    expected[:, 13] = expected[:, 0]
    assert np.array_equal(belief.drawable(), expected)


def test_the_open_hand_agent_plays_a_whole_game():
    agents = [OpenHandAgent(random_seed=101)] + [HeuristicAgent(random_seed=100 * (i + 1))
                                                 for i in range(1, 4)]
    for ctx in _decisions(5, agents):
        pass
    assert ctx.current_round_idx >= 0


def test_with_behaviour_opponents_keep_the_cards_that_fit_their_hands():
    agents = [HeuristicAgent(random_seed=100 * (i + 1)) for i in range(4)]
    ctx = next(_decisions(0, agents))
    view = PlayerView(ctx, 0)
    plain, modelled = TruthBelief(view, ctx), TruthBelief(view, ctx, behaviour_model=True)
    assert plain.let_go(1) == 1.0 and plain.take_chance(1, 0.3) == 0.3
    kappa = modelled.let_go(1)
    take = modelled.take_chance(2, 0.3)
    assert kappa.shape == (4, 13) and take.shape == (4, 13)
    assert np.all((take > 0) & (take < 1))
    # The card they'd most like to let go links to their hand less than the one they'd keep most
    from behaviour import link_counts
    links = link_counts(ctx.players[1].private_hand).sum(axis=0)
    held = ctx.players[1].private_hand[:, :13] > 0
    k_held = np.where(held, kappa, np.nan)
    first = np.unravel_index(np.nanargmax(k_held), k_held.shape)
    last = np.unravel_index(np.nanargmin(k_held), k_held.shape)
    assert links[first] <= links[last]
