"""Rebuild the late-study positions and ask the EV agents (counting and truth belief) for their discard."""
import random, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from agents import ProbabilisticAgent
from open_hand import OpenHandAgent
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from player_view import PlayerView
from rollout_lib import HeuristicPolicy

def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx); eng.advance()
    rng = random.Random(seed); out = []
    prob = ProbabilisticAgent(random_seed=seed)
    try:
        opn = OpenHandAgent(ctx, random_seed=seed)
    except TypeError:
        opn = OpenHandAgent(random_seed=seed); opn.game = ctx
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if (i == 0 and state == 'discard_phase' and not ctx.players[0].is_down
                and ctx.current_circuit >= 6 and rng.random() < 0.15):
            view = PlayerView(ctx, 0)
            t = time.time(); a = prob.select_action(state, view, legal); dt = time.time() - t
            b = opn.select_action(state, view, legal)
            out.append((legal.index(action), ctx.current_round_idx, ctx.current_circuit,
                        sum(p.is_down for p in ctx.players[1:]), len(legal), legal.index(a), legal.index(b), dt))
        eng.apply(action)
    return out

if __name__ == '__main__':
    z = np.load(sys.argv[1]); n = int(z['n'])
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(84000, 84085)) for r in g]
    keys = Counter(r[:5] for r in rows); by = {r[:5]: r for r in rows}
    def ci(x):
        x = np.asarray(x, float); return f'{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}'
    out = []
    for k in range(n):
        v, m = z[f'v{k}'], z[f'm{k}']
        key = (*map(int, m), v.shape[1])
        if keys.get(key) != 1: continue
        r = by[key]; j = v[0].mean(axis=1); row = [int(m[2]), j[r[5]], j[int(m[0])]]
        for a in (4, 2, 1):
            row += [j[v[a].mean(axis=1).argmin()], (j[v[a][:, :100].mean(axis=1).argmin()] + j[v[a][:, 100:].mean(axis=1).argmin()]) / 2,
                    np.mean([j[v[a][:, q:q + 50].mean(axis=1).argmin()] for q in (0, 50, 100, 150)])]
        out.append(row)
    R = np.array(out); c = R[:, 0]
    print(len(R), 'positions matched. Gain over the EV agent, by rollouts used to choose (200 / 100 / 50):')
    for nm, m in (('all', c > 0), ('circuit 6-7', c <= 7), ('circuit 8-10', (c >= 8) & (c <= 10)), ('circuit 11+', c >= 11)):
        print(f'  {nm:12s} n {m.sum():3d} EV over heuristic {ci((R[:, 2] - R[:, 1])[m])}')
        for q, arm in enumerate(('counting', 'belief', 'truth')):
            print(f'      {arm:9s} ' + ' | '.join(ci((R[:, 1] - R[:, 3 + 3 * q + w])[m]) for w in range(3)))
