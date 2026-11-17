"""
Late-round study: seat 0's discard decisions (not down) from circuit MIN_CIRCUIT on, in
HeuristicAgent games. Per candidate, N rollouts in each arm:
  judge    - real hands, every seat a HeuristicAgent (what really happens)
  truth    - real hands, opponents by the behaviour model
  belief   - deals drawn from the sampled Bayesian belief, behaviour-model opponents
  pinned   - publicly taken cards kept in place, the rest reshuffled, behaviour model
  counting - every hidden card reshuffled (PlayerView.lookahead), behaviour model
Usage: PYTHONPATH=. python study_late.py GAMES FIRST N OUT.npz [P] [MIN_CIRCUIT]
"""
import random, sys, time
from multiprocessing import Pool
import numpy as np
from bayes_belief import ChainDeals, History
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from rollout_lib import BehaviourPolicy, HeuristicPolicy, counting_copy, engine_at, truth_copy

N = int(sys.argv[3]); OFF = 300000
PROB = float(sys.argv[5]) if len(sys.argv) > 5 else 0.15
MIN_CIRCUIT = int(sys.argv[6]) if len(sys.argv) > 6 else 6
ARMS = ('judge', 'truth', 'belief', 'pinned', 'counting')


class Mixed:
    def __init__(self, seed):
        self.me, self.them = HeuristicPolicy(seed), BehaviourPolicy(seed)

    def act(self, ctx, state, i, legal):
        return (self.me if i == 0 else self.them).act(ctx, state, i, legal)


def rollout(world, action, j, policy):
    ctx = world.clone()
    ctx.seed, ctx.rng = None, random.Random(j)
    eng = engine_at(ctx, 'discard_phase')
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
        if (i == 0 and state == 'discard_phase' and not ctx.players[0].is_down
                and ctx.current_circuit >= MIN_CIRCUIT and rng.random() < PROB):
            v = np.zeros((len(ARMS), len(legal), N), dtype=np.float32)
            tag = seed * 1000 + len(out)
            belief = ChainDeals(ctx, hist, 0, N, tag, steps=600)
            pinned = ChainDeals(ctx, hist, 0, N, tag, use=())
            for j in range(N):
                worlds = (truth_copy(ctx, j), truth_copy(ctx, OFF + j), belief.world(j, random.Random(OFF + j)),
                          pinned.world(j, random.Random(OFF + j)), counting_copy(ctx, 0, OFF + j))
                for c, a in enumerate(legal):
                    for k, w in enumerate(worlds):
                        s = j if k == 0 else OFF + j
                        v[k, c, j] = rollout(w, a, s, HeuristicPolicy(s) if k == 0 else Mixed(s))
            out.append((v, np.array([legal.index(action), ctx.current_round_idx, ctx.current_circuit,
                                     sum(p.is_down for p in ctx.players[1:])])))
        hist.before(state, i, action, legal)
        eng.apply(action)
    return out


if __name__ == '__main__':
    games, first = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    with Pool(15) as p:
        rows = [r for g in p.imap_unordered(play, range(first, first + games)) for r in g]
    data = {}
    for k, (v, m) in enumerate(rows):
        data[f'v{k}'], data[f'm{k}'] = v, m
    np.savez_compressed(sys.argv[4], n=len(rows), **data)
    print(len(rows), 'positions in', round(time.time() - t0), 's')
