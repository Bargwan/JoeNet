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
    circ = np.array([c for _, _, c in P]); ncand = np.array([v.shape[1] for v, _, _ in P])
    print('Candidates per decision by circuit: ' + ', '.join(f'{nm} {ncand[m].mean():.1f}' for nm, m in
          (('6-7', circ <= 7), ('8-10', (circ >= 8) & (circ <= 10)), ('11+', circ >= 11))))
    def gain(a, k, m):
        g = [jj[r[:k]][v[a][r[:k]].mean(axis=1).argmin()] for (v, _, _), jj, r in zip(P, j, rank)]
        return ci((evv - np.array(g))[m])
    for a, arm in ((4, 'counting'), (2, 'belief')):
        print(f'{arm}, 200 rollouts each, by circuit: top 2 | top 3 | top 4 | top 6 | all')
        for nm, m in (('6-7', circ <= 7), ('8-10', (circ >= 8) & (circ <= 10)), ('11+', circ >= 11)):
            print(f'   circuit {nm:5s} n {m.sum():3d} best in top 4: {np.mean([jj.argmin() in r[:4] for jj, r, ok in zip(j, rank, m) if ok]):.2f} | '
                  + ' | '.join(gain(a, k, m) for k in (2, 3, 4, 6, 99)))
    # narrowing as rollouts come in: stages of (candidates kept, rollouts added)
    def race(a, plan):
        out, cost = [], []
        for (v, _, _), jj, r in zip(P, j, rank):
            alive = r[:plan[0][0]]; used = 0; spent = 0
            for keep, add in plan:
                alive = alive[np.argsort(v[a][alive][:, :used].mean(axis=1), kind='stable')[:keep]] if used else alive[:keep]
                spent += len(alive) * add; used += add
            out.append(jj[alive[v[a][alive][:, :used].mean(axis=1).argmin()]]); cost.append(spent)
        return ci(evv - np.array(out)), np.mean(cost)
    print('Narrowing the field as rollouts come in (candidates kept, rollouts added per stage):')
    for a, arm in ((4, 'counting'), (2, 'belief'), (1, 'truth')):
        for plan in ([(4, 200)], [(6, 50), (3, 50), (2, 100)], [(8, 25), (4, 25), (2, 150)], [(99, 25), (6, 25), (3, 50), (2, 100)],
                     [(6, 50), (4, 50), (2, 100)], [(4, 50), (2, 150)]):
            g, c = race(a, plan)
            print(f'   {arm:9s} {str(plan):48s} rollouts {c:5.0f}  gain {g}')
