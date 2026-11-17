"""
Rebuild the rollout study's positions and roll every candidate out with the opponents
simulated by the behaviour model (seat 0 still a HeuristicAgent), on the real hands
(truth) and on reshuffled unseen cards (counting). Fresh seeds, so these rollouts
share no shuffles with the exact-policy rollouts they are judged against.

Usage: PYTHONPATH=. python study_behaviour.py GAMES FIRST N OUT.npz [SHARPEN]
"""
import random, sys, time
from multiprocessing import Pool
import numpy as np
import behaviour
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from bayes_belief import ChainDeals, History
from rollout_lib import BehaviourPolicy, HeuristicPolicy, counting_copy, engine_at, truth_copy

N = int(sys.argv[3]); OFF = 200000; STEPS = 600
SHARPEN = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0


class Mixed:
    def __init__(self, seed):
        self.me, self.them = HeuristicPolicy(seed), BehaviourPolicy(seed, SHARPEN)

    def act(self, ctx, state, i, legal):
        return (self.me if i == 0 else self.them).act(ctx, state, i, legal)


def rollout(world, action, j):
    ctx = world.clone()
    ctx.seed, ctx.rng = None, random.Random(j)
    eng = engine_at(ctx, 'discard_phase')
    policy = Mixed(j)
    rnd = ctx.current_round_idx
    before = [p.score for p in ctx.players]
    eng.apply(action)
    while ctx.current_round_idx == rnd and (d := eng.decider()) is not None:
        state, i = d
        eng.apply(policy.act(ctx, state, i, ctx.legal_actions(i, state)))
    pts = [p.score - b for p, b in zip(ctx.players, before)]
    return pts[0] - sum(pts[1:]) / 3


def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx); eng.advance()
    rng = random.Random(seed); out = []; hist = History(ctx)
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if i == 0 and state == 'discard_phase' and not ctx.players[0].is_down and rng.random() < 0.04:
            C = len(legal)
            bt, bc = np.zeros((C, N), dtype=np.float32), np.zeros((C, N), dtype=np.float32)
            deals = ChainDeals(ctx, hist, 0, N, seed * 1000 + len(out), steps=STEPS)
            pinned = ChainDeals(ctx, hist, 0, N, seed * 1000 + len(out), use=())
            for j in range(N):
                wt, wc = deals.world(j, random.Random(OFF + j)), pinned.world(j, random.Random(OFF + j))
                for c, a in enumerate(legal):
                    bt[c, j], bc[c, j] = rollout(wt, a, OFF + j), rollout(wc, a, OFF + j)
            own, nxt = ctx.players[0].private_hand, ctx.players[1].private_hand
            lo, ln = behaviour.link_counts(own), behaviour.link_counts(nxt)
            feats = []
            for a in legal:
                s, r = int(a.suit), int(a.rank) % 13
                feats.append((ctx.config.card_penalty(a.rank), lo[0, s, r] - 1, lo[1, s, r], lo[2, s, r],
                              ln[0, s, r], ln[1, s, r], ln[2, s, r], float(ctx.players[1].is_down)))
            out.append((np.array(feats, dtype=np.float32),
                        np.array([legal.index(action), ctx.current_round_idx, ctx.current_circuit]), bt, bc))
        hist.before(state, i, action, legal)
        eng.apply(action)
    return out


if __name__ == '__main__':
    games, first = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    with Pool(15) as p:
        rows = [r for g in p.imap_unordered(play, range(first, first + games)) for r in g]
    data = {}
    for k, (f, m, bt, bc) in enumerate(rows):
        data[f'f{k}'], data[f'm{k}'], data[f'bt{k}'], data[f'bc{k}'] = f, m, bt, bc
    np.savez_compressed(sys.argv[4], n=len(rows), **data)
    print(len(rows), 'positions in', round(time.time() - t0), 's')
