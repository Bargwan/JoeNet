"""
Offline rollout study: where does knowing the hands change a discard, and why?

Positions: seat 0's discard decisions (not down) in games of HeuristicAgents (fast
engine). For each candidate discard, N rollouts to the end of the round, every seat
a HeuristicAgent, every candidate on the same shuffles and policy seeds:
  truth    - the real hands; only the stock's order reshuffled
  counting - the cards seat 0 can't see reshuffled among the hands and the stock
For every truth rollout, what followed: seat 0's and the opponents' round points,
whether the discard was taken by the next player or by a May-I, whether seat 0 went
down and out, how many turns it got, the next player's points. For every
candidate: its penalty, its links in seat 0's hand and in the next player's real hand.

Usage: PYTHONPATH=. python rollout_study.py GAMES FIRST N OUT.npz
"""
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import behaviour
from actions import CallMayI, PickDiscard
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from rollout_lib import HeuristicPolicy, counting_copy, engine_at, truth_copy

N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
EVENTS = ('mine', 'opp', 'taken', 'may_i', 'down', 'out', 'turns', 'next_pts', 'next_out')


def rollout(world, action, j, track):
    ctx = world.clone()
    ctx.seed, ctx.rng = None, random.Random(j)
    eng = engine_at(ctx, 'discard_phase')
    policy = HeuristicPolicy(j)
    rnd = ctx.current_round_idx
    before = [p.score for p in ctx.players]
    eng.apply(action)
    card = ctx.discard_pile[-1] if ctx.current_round_idx == rnd else None
    taken = may_i = turns = 0
    while ctx.current_round_idx == rnd and (d := eng.decider()) is not None:
        state, i = d
        a = policy.act(ctx, state, i, ctx.legal_actions(i, state))
        if card is not None and ctx.discard_pile and ctx.discard_pile[-1] is card:
            taken += state == 'pickup_decision' and a == PickDiscard()
            may_i += state == 'may_i_decision' and a == CallMayI()
        turns += i == 0 and state == 'pickup_decision'
        eng.apply(a)
    pts = [p.score - b for p, b in zip(ctx.players, before)]
    if not track:
        return pts[0] - sum(pts[1:]) / 3
    return (pts[0], sum(pts[1:]) / 3, taken, may_i, ctx.last_round_down[0],
            not ctx.last_round_hands[0], turns, pts[1], not ctx.last_round_hands[1])


def study(ctx, legal):
    C = len(legal)
    truth = np.zeros((len(EVENTS), C, N), dtype=np.float32)
    count = np.zeros((C, N), dtype=np.float32)
    for j in range(N):
        world_t, world_c = truth_copy(ctx, j), counting_copy(ctx, 0, j)
        for c, action in enumerate(legal):
            truth[:, c, j] = rollout(world_t, action, j, True)
            count[c, j] = rollout(world_c, action, j, False)
    own, nxt = ctx.players[0].private_hand, ctx.players[1].private_hand
    lo, ln = behaviour.link_counts(own), behaviour.link_counts(nxt)
    feats = []
    for a in legal:
        s, r = int(a.suit), int(a.rank) % 13
        feats.append((ctx.config.card_penalty(a.rank),
                      lo[0, s, r] - 1, lo[1, s, r], lo[2, s, r],      # own: same rank (others), run 1, run 2
                      ln[0, s, r], ln[1, s, r], ln[2, s, r],          # next player's real hand
                      float(ctx.players[1].is_down)))
    return truth, count, np.array(feats, dtype=np.float32)


def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx)
    eng.advance()
    rng = random.Random(seed)
    out = []
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if i == 0 and state == 'discard_phase' and not ctx.players[0].is_down and rng.random() < 0.04:
            truth, count, feats = study(ctx, legal)
            out.append((truth, count, feats, legal.index(action), ctx.current_round_idx, ctx.current_circuit))
        eng.apply(action)
    return out


if __name__ == '__main__':
    games, first = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    with Pool(15) as p:
        rows = [r for g in p.imap_unordered(play, range(first, first + games)) for r in g]
    data = {}
    for k, (truth, count, feats, played, rnd, circuit) in enumerate(rows):
        data[f't{k}'], data[f'c{k}'], data[f'f{k}'] = truth, count, feats
        data[f'm{k}'] = np.array([played, rnd, circuit])
    np.savez_compressed(sys.argv[4], n=len(rows), **data)
    print(len(rows), 'positions in', round(time.time() - t0), 's')
