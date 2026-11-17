"""Stage 2: does the sampled belief put more probability on the real hands than counting?
Usage: PYTHONPATH=. python belief_check.py GAMES FIRST K"""
import random, sys
from multiprocessing import Pool
import numpy as np
import behaviour
from belief_state import BeliefState
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from player_view import PlayerView
from rollout_lib import HeuristicPolicy
from bayes_belief import ChainDeals, Deals, History, discard_logp, take_logp, links_b

K = int(sys.argv[3])
A = ('discard', 'take', 'may_i')
USES = {'pinned': ((), 0, 1.0), 'takes': (('take', 'may_i'), 300, 1.0), 'discards': (('discard',), 300, 1.0), 'all 100': (A, 100, 1.0), 'all 300': (A, 300, 1.0), 'all 900': (A, 900, 1.0), 'all half': (A, 300, 0.5)}

def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx); eng.advance()
    hist = History(ctx); rng = random.Random(seed); out = []
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if i == 0 and state == 'discard_phase' and not ctx.players[0].is_down and rng.random() < 0.1:
            b = BeliefState(PlayerView(ctx, 0))
            row = {'circuit': ctx.current_circuit, 'round': ctx.current_round_idx, 'cells': {}}
            for name, (use, steps, power) in USES.items():
                dl = ChainDeals(ctx, hist, 0, K, seed * 1000 + len(out), use, steps, power)
                row[name] = (dl.accepted, dl.true_logw - np.mean(dl.logw) / power)
                for j in dl.slots:
                    known = b.known[j][:, :13]
                    m = b.unseen[:, :13] > 0
                    row['cells'].setdefault(j, {})[name] = (dl.expected(j) - known)[m]
                    row['cells'][j]['truth'] = (dl.true[j] - known)[m]
                    row['cells'][j]['count'] = (b.layers[j][:, :13] - known)[m]
                    row['cells'][j]['down'] = ctx.players[j].is_down
                    row['cells'][j]['upstream'] = j == 3
            out.append(row)
        hist.before(state, i, action, legal)
        eng.apply(action)
    return out

def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

if __name__ == '__main__':
    # the batched model must match behaviour.py
    g = np.random.default_rng(1); h = (g.random((3, 4, 13)) < 0.2).astype(float); h[:, 1, 4] = 1
    cfg = GameContext(num_players=4, seed=1).config
    for k in range(3):
        h14 = np.concatenate([h[k], h[k][:, :1]], axis=1)
        lg = behaviour.let_go(h14, 'mixed', cfg) * h[k]
        assert abs(np.log(lg[1, 4] / lg.sum()) - discard_logp(h, 1, 4, 'mixed', cfg)[k]) < 1e-9
        assert abs(np.log(behaviour.take_chance(h14, 'runs', cfg, 'take')[2, 7]) - take_logp(h, 2, 7, True, 'runs', cfg, 'take')[k]) < 1e-9
    print('batched model matches behaviour.py')
    games, first = int(sys.argv[1]), int(sys.argv[2])
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(first, first + games)) for r in g]
    print(len(rows), 'positions;', K, 'deals each')
    circ = np.array([r['circuit'] for r in rows])
    for name in USES:
        ess = np.array([r[name][0] for r in rows]); lr = np.array([r[name][1] for r in rows])
        print(f'  {name:9s} swaps accepted {ess.mean():.3f}; '
              f'real minus sampled mean log likelihood: {lr.mean():+.3f} ± {1.96 * lr.std(ddof=1) / np.sqrt(len(lr)):.3f}')
    def table(label, keep):
        cells = [c for r in rows if keep(r) for c in r['cells'].values()]
        for sub, f in (('all opponents', lambda c: True), ('not down', lambda c: not c['down']), ('down', lambda c: c['down']),
                       ('upstream', lambda c: c['upstream'])):
            cs = [c for c in cells if f(c)]
            if not cs: continue
            y = np.concatenate([c['truth'] for c in cs])
            line = f'  {label:12s} {sub:14s} cells {len(y):7d}'
            for name in ('count', *USES):
                p = np.concatenate([c[name] for c in cs])
                line += f' | {name} mse {np.mean((p - y) ** 2):.4f} auc {auc(p, y > 0):.3f}'
            print(line)
    print('Expected unseen copies in each opponent\'s hand vs the real hand (cells = cards with unseen copies):')
    table('all', lambda r: True)
    for nm, lo, hi in (('circuit<=3', 0, 3), ('circuit 4-7', 4, 7), ('circuit>=8', 8, 99)):
        table(nm, lambda r: lo <= r['circuit'] <= hi)
