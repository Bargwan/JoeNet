"""
Feasibility prototype for Monte Carlo rollouts (scratch, not project code).

A rollout plays the current round to its end on a copy of the game with the fast
engine, every seat following a fast policy:
  BehaviourPolicy - behaviour.py for players who aren't down (take, May-I, discard),
                    simple rules otherwise (go down when able, place what fits,
                    discard the costliest card)
  HeuristicPolicy - a HeuristicAgent per seat (the opponents' real decision code)
"""
import random

import numpy as np

import behaviour
from actions import (CallMayI, Discard, EndTablePlay, GoDown, Pass, PickDiscard, PickStock,
                     Place, Wait)
from agents import HeuristicAgent
from cards import Rank, Suit
from fast_engine import JoeEngine as FastEngine
from player_view import PlayerView


class BehaviourPolicy:
    def __init__(self, seed=0, sharpen=1.0):
        # sharpen: the discard weights are raised to this power (1 = the fitted
        # chances; larger favours the model's top choices; None = always the top one)
        self.rng = random.Random(seed)
        self.sharpen = sharpen
        self.taken = {}   # player -> face taken from the discard pile this turn

    def act(self, ctx, state, i, legal):
        player = ctx.players[i]
        kind = behaviour.objective_kind(*ctx.config.objective_map[ctx.current_round_idx])
        if state == 'pickup_decision':
            self.taken[i] = None
            if PickDiscard() not in legal:
                return PickStock()
            top = ctx.discard_pile[-1]
            s, r = int(top.suit), int(top.rank) % 13
            if player.is_down:
                take = bool(ctx.placement_destinations(s, r))
            else:
                p = behaviour.take_chance(player.private_hand, kind, ctx.config, 'take')[s, r]
                take = self.rng.random() < p
            if take:
                self.taken[i] = (s, r)
                return PickDiscard()
            return PickStock()
        if state == 'may_i_decision':
            top = ctx.discard_pile[-1]
            p = behaviour.take_chance(player.private_hand, kind, ctx.config, 'may_i')[
                int(top.suit), int(top.rank) % 13]
            return CallMayI() if self.rng.random() < p else Pass()
        if state == 'go_down_decision':
            return legal[0]
        if state == 'table_play_phase':
            return legal[0]   # a Place if any, else EndTablePlay
        # discard
        faces = [(int(a.suit), int(a.rank) % 13) for a in legal]
        if len(faces) > 1 and self.taken.get(i) in faces:
            keep = faces.index(self.taken[i])
            faces, legal = faces[:keep] + faces[keep + 1:], legal[:keep] + legal[keep + 1:]
        if player.is_down:
            cost = [ctx.config.card_penalty(r) for _, r in faces]
            best = max(cost)
            return self.rng.choice([a for a, c in zip(legal, cost) if c == best])
        weights = behaviour.let_go(player.private_hand, kind, ctx.config)
        if self.sharpen is None:
            w = [float(weights[s, r]) for s, r in faces]
            best = max(w)
            return self.rng.choice([a for a, x in zip(legal, w) if x >= best * (1 - 1e-9)])
        w = [float(weights[s, r] ** self.sharpen * player.private_hand[s, r]) for s, r in faces]
        return self.rng.choices(legal, weights=w)[0]


class HeuristicPolicy:
    def __init__(self, seed=0, num_players=4):
        self.agents = [HeuristicAgent(random_seed=seed * 10 + i) for i in range(num_players)]

    def act(self, ctx, state, i, legal):
        return self.agents[i].select_action(state, PlayerView(ctx, i), legal)


def engine_at(ctx, state_id):
    """A fast engine on `ctx`, set to wait at the decision `state_id`."""
    eng = FastEngine(ctx)
    eng.current_state = getattr(FastEngine, state_id)
    return eng


def play_round(eng, policy, first_action=None):
    """Plays to the end of the current round; returns each player's points for it."""
    ctx = eng.ctx
    rnd = ctx.current_round_idx
    before = [p.score for p in ctx.players]
    if first_action is not None:
        eng.apply(first_action)
    while ctx.current_round_idx == rnd and (d := eng.decider()) is not None:
        state, i = d
        eng.apply(policy.act(ctx, state, i, ctx.legal_actions(i, state)))
    return [p.score - b for p, b in zip(ctx.players, before)]


def truth_copy(ctx, seed):
    """A copy of the game with the real hands; only the stock's order is reshuffled."""
    copy = ctx.clone()
    rng = random.Random(seed)
    rng.shuffle(copy.deck)
    copy.seed, copy.rng = None, rng
    return copy


def counting_copy(ctx, player_idx, seed):
    """A copy with the cards the player can't see reshuffled (PlayerView.lookahead)."""
    return PlayerView(ctx, player_idx).lookahead(seed)
