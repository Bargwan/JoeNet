"""Is the belief better at locating an opponent's linked cards than their isolated ones?"""
import random, sys
from multiprocessing import Pool
import numpy as np
import behaviour
from belief_state import BeliefState
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from player_view import PlayerView
from rollout_lib import HeuristicPolicy
from bayes_belief import ChainDeals, History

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
            dl = ChainDeals(ctx, hist, 0, 150, seed * 1000 + len(out), steps=300)
            for j in dl.slots:
                if ctx.players[j].is_down:
                    continue
                known = b.known[j][:, :13]; m = b.unseen[:, :13] > 0
                true = dl.true[j]
                lk = behaviour.link_counts(true)
                linked = ((lk[0] - (true > 0)) + lk[1] + lk[2]) > 0
                out.append((ctx.current_circuit, j == 3, (true - known)[m], linked[m],
                            (b.layers[j][:, :13] - known)[m], (dl.expected(j) - known)[m]))
        hist.before(state, i, action, legal)
        eng.apply(action)
    return out

def auc(p, y):
    o = np.argsort(p, kind='stable'); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

if __name__ == '__main__':
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(92000, 92030)) for r in g]
    def show(label, rs):
        y = np.concatenate([r[2] for r in rs]) > 0; L = np.concatenate([r[3] for r in rs])
        c = np.concatenate([r[4] for r in rs]); q = np.concatenate([r[5] for r in rs])
        held_l, held_i, absent = y & L, y & ~L, ~y
        print(f'{label:12s} held+linked n {held_l.sum():5d}: counting {c[held_l].mean():.3f} belief {q[held_l].mean():.3f} | '
              f'held+isolated n {held_i.sum():5d}: counting {c[held_i].mean():.3f} belief {q[held_i].mean():.3f} | '
              f'not held n {absent.sum():6d}: counting {c[absent].mean():.3f} belief {q[absent].mean():.3f}')
        for nm, pos in (('linked vs not held', held_l), ('isolated vs not held', held_i)):
            k = pos | absent
            print(f'{"":12s}   AUC {nm}: counting {auc(c[k], pos[k]):.3f} belief {auc(q[k], pos[k]):.3f}')
    print(len(rows), 'opponent hands (not down). Mean expected unseen copies the belief puts on a card:')
    show('all', rows)
    show('upstream', [r for r in rows if r[1]])
    for nm, lo, hi in (('circuit<=3', 0, 3), ('circuit 4-7', 4, 7), ('circuit>=8', 8, 99)):
        show(nm, [r for r in rows if lo <= r[0] <= hi])
