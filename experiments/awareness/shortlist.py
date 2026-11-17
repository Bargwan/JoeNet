"""Shortlist test: rollouts only on the EV agent's top-k discards (late-study positions)."""
import random, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
from agents import ProbabilisticAgent
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from player_view import PlayerView
from rollout_lib import HeuristicPolicy
from tensors import remove_card

def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx); eng.advance()
    rng = random.Random(seed); out = []
    agent = ProbabilisticAgent(random_seed=seed)
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if (i == 0 and state == 'discard_phase' and not ctx.players[0].is_down
                and ctx.current_circuit >= 6 and rng.random() < 0.15):
            view = PlayerView(ctx, 0); own = ctx.players[0].private_hand
            agent.select_action(state, view, legal)
            ev = []
            for a in legal:
                h = own.copy(); remove_card(h, int(a.suit), int(a.rank))
                ev.append(agent._outlook(h, view, 0)['ev'])
            out.append(((legal.index(action), ctx.current_round_idx, ctx.current_circuit,
                         sum(p.is_down for p in ctx.players[1:]), len(legal)), np.array(ev)))
        eng.apply(action)
    return out

if __name__ == '__main__':
    z = np.load(sys.argv[1]); n = int(z['n'])
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(84000, 84085)) for r in g]
    keys = Counter(r[0] for r in rows); by = dict(rows)
    P = []
    for k in range(n):
        v, m = z[f'v{k}'], z[f'm{k}']
        key = (*map(int, m), v.shape[1])
        if keys.get(key) == 1:
            P.append((v, by[key], int(m[2])))
    def ci(x):
        x = np.asarray(x, float); return f'{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}'
    print(len(P), 'positions; candidates', round(np.mean([v.shape[1] for v, _, _ in P]), 1))
    rank = [np.argsort(-ev, kind='stable') for _, ev, _ in P]
    j = [v[0].mean(axis=1) for v, _, _ in P]
    best = np.array([jj.min() for jj in j]); evv = np.array([jj[r[0]] for jj, r in zip(j, rank)])
    print('Judge\'s best card is in the EV agent\'s top k: ' + ', '.join(
        f'k={k} {np.mean([jj.argmin() in r[:k] for jj, r in zip(j, rank)]):.2f}' for k in (1, 2, 3, 4, 6)))
    print('Most a perfect chooser could gain over the EV agent within the top k: ' + ', '.join(
        f'k={k} {np.mean([jj[r[0]] - jj[r[:k]].min() for jj, r in zip(j, rank)]):.1f}' for k in (2, 3, 4, 6, 99)))
    for a, arm in ((4, 'counting'), (2, 'belief'), (1, 'truth')):
        print(f'{arm}: gain over the EV agent\'s discard (rollouts per candidate: 200 | 100 | 50)')
        for k in (2, 3, 4, 6, 99):
            cells = []
            for chunks in ([slice(0, 200)], [slice(0, 100), slice(100, 200)], [slice(q, q + 50) for q in (0, 50, 100, 150)]):
                g = [np.mean([jj[r[:k]][v[a][r[:k]][:, c].mean(axis=1).argmin()] for c in chunks]) for (v, _, _), jj, r in zip(P, j, rank)]
                cells.append(ci(evv - np.array(g)))
            print(f'   top {k if k < 99 else "all":>3}: ' + ' | '.join(cells))
    # keep the EV agent's card unless a rival beats it clearly (paired, in standard errors)
    print('counting, top 4, switch from the EV agent\'s card only if a rival is better by T standard errors (200 rollouts):')
    for T in (0, 1, 2, 3):
        g, sw = [], []
        for (v, _, _), jj, r in zip(P, j, rank):
            x = v[4][r[:4]]; d = x[0][None] - x[1:]          # positive = rival better
            t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(d.shape[1]) + 1e-9)
            pick = r[1 + t.argmax()] if t.max() > T else r[0]
            g.append(jj[pick]); sw.append(pick != r[0])
        print(f'   T={T}: gain {ci(evv - np.array(g))}; switches {np.mean(sw):.2f}')
