"""Tests for PlayerView: an agent sees its own hand and public information only."""
import pytest

from game_context import GameContext
from player import Player
from player_view import OpponentInfo, PlayerView
from tests.test_utils import verify_mass_integrity


class _Asserter:
    def assertEqual(self, first, second, msg=None):
        assert first == second, msg


def dealt_game(seed=3):
    ctx = GameContext(num_players=4, seed=seed)
    ctx.choose_first_dealer()
    ctx.execute_deal()
    return ctx


def test_opponents_are_seen_only_through_public_facts():
    ctx = dealt_game()
    players = PlayerView(ctx, 1).players
    assert isinstance(players[1], Player)
    for i in (0, 2, 3):
        assert isinstance(players[i], OpponentInfo)
        assert players[i].hand_size == 11
        assert not hasattr(players[i], 'hand_list')


def test_only_the_viewers_own_objective_can_be_checked():
    view = PlayerView(dealt_game(), 1)
    view.check_hand_objective(1)
    with pytest.raises(ValueError):
        view.check_hand_objective(2)


def test_public_counts_are_read_only_and_live():
    ctx = dealt_game()
    view = PlayerView(ctx, 0)
    with pytest.raises(ValueError):
        view.table_sets[0, 0] = 1
    ctx.table_sets[0, 5] = 1
    assert view.table_sets[0, 5] == 1


def test_lookahead_keeps_what_the_viewer_knows():
    ctx = dealt_game()
    copy = PlayerView(ctx, 2).lookahead()

    assert [c.id for c in copy.players[2].hand_list] == [c.id for c in ctx.players[2].hand_list]
    assert [len(p.hand_list) for p in copy.players] == [len(p.hand_list) for p in ctx.players]
    assert copy.discard_pile == ctx.discard_pile
    assert len(copy.deck) == len(ctx.deck)
    verify_mass_integrity(_Asserter(), copy, expected_total=104)


def test_lookahead_reshuffles_what_the_viewer_cannot_see():
    ctx = dealt_game()
    copy = PlayerView(ctx, 2).lookahead()
    real_hidden = [c.id for c in ctx.deck] + [c.id for i in (0, 1, 3)
                                              for c in ctx.players[i].hand_list]
    copy_hidden = [c.id for c in copy.deck] + [c.id for i in (0, 1, 3)
                                               for c in copy.players[i].hand_list]
    assert sorted(copy_hidden) == sorted(real_hidden)
    assert copy_hidden != real_hidden


def test_lookahead_never_touches_the_real_games_random_generator():
    ctx = dealt_game()
    before = ctx.rng.getstate()
    copy = PlayerView(ctx, 0).lookahead()
    copy.rng.random()
    assert ctx.rng.getstate() == before
