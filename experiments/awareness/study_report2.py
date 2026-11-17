import sys
import numpy as np
z, e = np.load(sys.argv[1]), np.load(sys.argv[2]); n = int(z['n'])
NM = ['penalty', 'own set', 'own run', 'stock set', 'stock run', 'upstream set', 'upstream run', 'others set', 'others run']
P = []
for k in range(n):
    f, x = z[f'f{k}'], e[f'x{k}']
    X = np.column_stack([f[:, 0], f[:, 1], f[:, 2] + f[:, 3], x[:, 0], x[:, 1] + x[:, 2], x[:, 3], x[:, 4] + x[:, 5], x[:, 6], x[:, 7] + x[:, 8]])
    P.append((z[f't{k}'], z[f'c{k}'], X, z[f'm{k}']))
N = P[0][0].shape[2]; H = N // 2
halves = [(slice(0, H), slice(H, N)), (slice(H, N), slice(0, H))]
def ci(x):
    x = np.asarray(x, float); return f'{x.mean():+.3f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}'
def fe_reg(rows, y_of, cols):
    X, Y, G = [], [], []
    for g, (t, c, f, m) in enumerate(rows):
        x = f[:, cols].astype(float); y = y_of(t, c)
        X.append(x - x.mean(axis=0)); Y.append(y - y.mean()); G.append(np.full(len(y), g))
    X, Y, G = np.vstack(X), np.concatenate(Y), np.concatenate(G)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]; res = Y - X @ b; XtX = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[G == g].T @ res[G == g], X[G == g].T @ res[G == g]) for g in range(len(rows)))
    return b, np.sqrt(np.diag(XtX @ meat @ XtX))
cols = list(range(9))
tv = lambda t, c: (t[0] - t[1]).mean(axis=1)
print('Cost of discarding a card (points, + = worse for seat 0), per related card, by where that card really is')
for name, y in (('truth', tv), ('counting', lambda t, c: c.mean(axis=1)), ('truth - counting', lambda t, c: tv(t, c) - c.mean(axis=1)),
                ('truth: went down', lambda t, c: t[4].mean(axis=1)), ('truth: went out', lambda t, c: t[5].mean(axis=1))):
    b, se = fe_reg(P, y, cols); print(f'  {name}')
    for k in cols: print(f'      {NM[k]:13s} {b[k]:+.3f} ± {1.96 * se[k]:.3f}')
print('\nThe card chosen: mean related cards by place (truth / counting / heuristic / all candidates)')
ch = {k: [] for k in 'tcpa'}
for t, c, X, m in P:
    ch['t'].append(X[tv(t, c).argmin()]); ch['c'].append(X[c.mean(axis=1).argmin()]); ch['p'].append(X[int(m[0])]); ch['a'].append(X.mean(axis=0))
for k in cols:
    print(f'   {NM[k]:13s}' + ''.join(f'{np.mean([r[k] for r in ch[q]]):8.2f}' for q in 'tcpa')
          + '   truth minus counting ' + ci([a[k] - b[k] for a, b in zip(ch['t'], ch['c'])]))
# cheap correction: counting rollouts + fitted place terms, 5-fold by position
for label, cc in (('all place terms', [3, 4, 5, 6, 7, 8]), ('stock and others only', [3, 4, 7, 8])):
    gain = np.zeros(n); fold = np.random.default_rng(0).permutation(n) % 5
    for k in range(5):
        b, _ = fe_reg([p for i, p in enumerate(P) if fold[i] != k], lambda t, c: tv(t, c) - c.mean(axis=1), cc)
        for i in np.where(fold == k)[0]:
            t, c, X, m = P[i]
            for a, h in halves:
                cv = c[:, a].mean(axis=1); j = (t[0, :, h] - t[1, :, h]).mean(axis=1)
                gain[i] += (j[cv.argmin()] - j[(cv + X[:, cc] @ b).argmin()]) / 2
    print(f'\nCounting rollouts + fitted terms ({label}), cross-validated: gain over counting {ci(gain)}')
# a rollout-free rule: linear score from features only
for label, cc in (('public features only (penalty, own links)', [0, 1, 2]), ('plus true places', cols)):
    gt = np.zeros(n); fold = np.random.default_rng(0).permutation(n) % 5
    for k in range(5):
        b, _ = fe_reg([p for i, p in enumerate(P) if fold[i] != k], tv, cc)
        for i in np.where(fold == k)[0]:
            t, c, X, m = P[i]; j = tv(t, c)
            gt[i] = j[int(m[0])] - j[(X[:, cc] @ b).argmin()]
    print(f'Linear rule, no rollouts ({label}): gain over the HeuristicAgent\'s choice {ci(gt)}')
