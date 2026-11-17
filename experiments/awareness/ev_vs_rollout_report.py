import sys
import numpy as np
z, e = np.load(sys.argv[1]), np.load(sys.argv[2]); n = int(z['n'])
EV = ('mine', 'opp', 'taken', 'may_i', 'down', 'out', 'turns', 'next_pts', 'next_out')
P = [dict(t=z[f't{k}'], c=z[f'c{k}'], f=z[f'f{k}'], m=z[f'm{k}'], e=e[f'e{k}'], ev=int(e[f'p{k}'][0]), pw0=float(e[f'p{k}'][1])) for k in range(n)]
N = P[0]['t'].shape[2]; H = N // 2
halves = [(slice(0, H), slice(H, N)), (slice(H, N), slice(0, H))]
def ci(x, d=2):
    x = np.asarray(x, float); return f'{x.mean():+.{d}f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.{d}f}'
tv = lambda p, s=slice(None): (p['t'][0, :, s] - p['t'][1, :, s]).mean(axis=1)
# A. headline
g = {k: np.zeros(n) for k in ('roll-ev', 'ev-heur', 'truth-ev')}; evd = np.zeros((n, len(EV)))
for i, p in enumerate(P):
    for a, b in halves:
        j = tv(p, b); ic = p['c'][:, a].mean(axis=1).argmin(); it = tv(p, a).argmin()
        g['roll-ev'][i] += (j[p['ev']] - j[ic]) / 2; g['truth-ev'][i] += (j[p['ev']] - j[it]) / 2
        eb = p['t'][:, :, b].mean(axis=2); evd[i] += (eb[:, ic] - eb[:, p['ev']]) / 2
    j = tv(p); g['ev-heur'][i] = j[int(p['m'][0])] - j[p['ev']]
print(n, 'positions (all circuits), exact-code opponents in every rollout. Points gained per decision:')
print('   EV agent over HeuristicAgent      ', ci(g['ev-heur']))
print('   counting rollouts over EV agent   ', ci(g['roll-ev']))
print('   truth rollouts over EV agent      ', ci(g['truth-ev']))
circ = np.array([p['m'][2] for p in P])
for nm, m in (('circuit<=3', circ <= 3), ('circuit 4-7', (circ >= 4) & (circ <= 7)), ('circuit>=8', circ >= 8)):
    print(f'      {nm:12s} n {m.sum():3d} counting rollouts over EV {ci(g["roll-ev"][m])}')
same = np.mean([p['c'].mean(axis=1).argmin() == p['ev'] for p in P])
print(f'   same card chosen by EV and counting rollouts: {same:.2f}; EV and HeuristicAgent: {np.mean([p["ev"] == int(p["m"][0]) for p in P]):.2f}')
print('B. What follows: counting-rollout choice minus EV choice (held-out truth rollouts)')
for i, nm in enumerate(EV):
    print(f'      {nm:9s} {ci(evd[:, i], 3)}')
# C. the cards
FN = ('penalty', 'own same rank', 'own run1', 'own run2')
print('C. The card discarded (means): EV / counting rollouts / truth rollouts / heuristic / all candidates')
def chosen(p, who):
    return {'ev': p['ev'], 'roll': p['c'].mean(axis=1).argmin(), 'truth': tv(p).argmin(), 'heur': int(p['m'][0])}[who]
for k, nm in enumerate(FN):
    print(f'      {nm:14s}' + ''.join(f'{np.mean([p["f"][chosen(p, w), k] for p in P]):8.2f}' for w in ('ev', 'roll', 'truth', 'heur'))
          + f'{np.mean([p["f"][:, k].mean() for p in P]):8.2f}')
print('      EV\'s own p_win after the discard (minus its best candidate\'s): ' + ', '.join(
    f'{w} {np.mean([p["e"][chosen(p, w), 1] - p["e"][:, 1].max() for p in P]):+.3f}' for w in ('ev', 'roll', 'truth', 'heur')))
print('      share of discards that keep EV\'s best p_win (within 0.005): ' + ', '.join(
    f'{w} {np.mean([p["e"][chosen(p, w), 1] >= p["e"][:, 1].max() - 0.005 for p in P]):.2f}' for w in ('ev', 'roll', 'truth', 'heur')))
# D. regressions with position fixed effects
def fe(y_of, x_of, rows=P):
    X, Y, G = [], [], []
    for gi, p in enumerate(rows):
        x = np.atleast_2d(x_of(p)).T if np.ndim(x_of(p)) == 1 else x_of(p); y = y_of(p)
        X.append(x - x.mean(axis=0)); Y.append(y - y.mean()); G.append(np.full(len(y), gi))
    X, Y, G = np.vstack(X), np.concatenate(Y), np.concatenate(G)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]; res = Y - X @ b; XtX = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[G == gi].T @ res[G == gi], X[G == gi].T @ res[G == gi]) for gi in range(len(rows)))
    return b, 1.96 * np.sqrt(np.diag(XtX @ meat @ XtX)), 1 - (res ** 2).sum() / (Y ** 2).sum()
print('D. Within a decision, across candidates (slope 1 = EV agent\'s differences are right):')
for nm, y, x in (('went down ~ p_win', lambda p: p['t'][4].mean(axis=1), lambda p: p['e'][:, 1]),
                 ('went out ~ p_out', lambda p: p['t'][5].mean(axis=1), lambda p: p['e'][:, 3]),
                 ('margin (opp - mine) ~ EV/3', lambda p: -tv(p), lambda p: p['e'][:, 0] / 3),
                 ('counting-rollout margin ~ EV/3', lambda p: -p['c'].mean(axis=1), lambda p: p['e'][:, 0] / 3)):
    b, s, r2 = fe(y, x)
    print(f'      {nm:32s} slope {b[0]:+.3f} ± {s[0]:.3f}  R2 {r2:.3f}')
cols = lambda p: np.column_stack([p['e'][:, 0] / 3, p['f'][:, 0], p['f'][:, 1], p['f'][:, 2] + p['f'][:, 3]])
for nm, y in (('truth margin', lambda p: -tv(p)), ('counting-rollout margin', lambda p: -p['c'].mean(axis=1))):
    b, s, r2 = fe(y, cols)
    print(f'      {nm} ~ EV/3 {b[0]:+.3f}±{s[0]:.3f}, penalty {b[1]:+.3f}±{s[1]:.3f}, own same rank {b[2]:+.2f}±{s[2]:.2f}, own run links {b[3]:+.2f}±{s[3]:.2f}  R2 {r2:.3f}')
b, s, r2 = fe(lambda p: -tv(p), lambda p: np.column_stack([p['f'][:, 0], p['f'][:, 1], p['f'][:, 2] + p['f'][:, 3]]))
print(f'      truth margin ~ features only: R2 {r2:.3f}')
# E. cheap corrections, 5-fold by position
fold = np.random.default_rng(0).permutation(n) % 5
for label, xf in (('EV/3 + penalty', lambda p: np.column_stack([p['e'][:, 0] / 3, p['f'][:, 0]])),
                  ('EV/3 + penalty + own links', cols),
                  ('p_win + penalty + own links (no EV)', lambda p: np.column_stack([p['e'][:, 1], p['f'][:, 0], p['f'][:, 1], p['f'][:, 2] + p['f'][:, 3]]))):
    gain = np.zeros(n)
    for k in range(5):
        b, _, _ = fe(lambda p: -p['c'].mean(axis=1), xf, [p for i, p in enumerate(P) if fold[i] != k])
        for i in np.where(fold == k)[0]:
            j = tv(P[i]); gain[i] = j[P[i]['ev']] - j[(xf(P[i]) @ b).argmax()]
    print(f'E. Linear rule fitted to counting rollouts ({label}), cross-validated: gain over EV agent {ci(gain)}')
# F. where EV loses most
loss = g['roll-ev']; pw0 = np.array([p['pw0'] for p in P]); spread = np.array([np.ptp(p['e'][:, 1]) for p in P])
for nm, m in (('EV p_win now < 0.5', pw0 < 0.5), ('EV p_win now 0.5-0.8', (pw0 >= 0.5) & (pw0 < 0.8)), ('EV p_win now >= 0.8', pw0 >= 0.8)):
    print(f'F. {nm:22s} n {m.sum():3d}  counting rollouts over EV {ci(loss[m])}')
