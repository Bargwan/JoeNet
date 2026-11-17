import sys
import numpy as np
EV = ('mine', 'opp', 'taken', 'may_i', 'down', 'out', 'turns', 'next_pts', 'next_out')
FN = ('penalty', 'own same rank', 'own run1', 'own run2', 'next same rank', 'next run1', 'next run2', 'next down')
z = np.load(sys.argv[1]); n = int(z['n'])
P = [(z[f't{k}'], z[f'c{k}'], z[f'f{k}'], z[f'm{k}']) for k in range(n)]
N = P[0][0].shape[2]; H = N // 2
halves = [(slice(0, H), slice(H, N)), (slice(H, N), slice(0, H))]

def ci(x):
    x = np.asarray(x, float)
    return f'{x.mean():+.3f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}'

def val(t, s):            # seat 0's points minus opponents' average (lower is better)
    return (t[0, :, s] - t[1, :, s]).mean(axis=1)

print(n, 'positions;', N, 'rollouts per candidate; candidates per decision', round(np.mean([p[0].shape[1] for p in P]), 1))
# 1. headline, cross-fitted: choose on one half, judge on the other truth half
rows = {k: [] for k in ('tc', 'tp', 'cp')}
ev = {k: [] for k in ('tc', 'tp')}
ft = {k: [] for k in ('truth', 'count', 'played', 'all')}
differ = []; meta = []
for t, c, f, m in P:
    r = {k: 0.0 for k in rows}; e = {k: np.zeros(len(EV)) for k in ev}
    for a, b in halves:
        it, ic, ip = val(t, a).argmin(), c[:, a].mean(axis=1).argmin(), int(m[0])
        j = val(t, b)
        r['tc'] += (j[ic] - j[it]) / 2; r['tp'] += (j[ip] - j[it]) / 2; r['cp'] += (j[ip] - j[ic]) / 2
        eb = t[:, :, b].mean(axis=2)
        e['tc'] += (eb[:, it] - eb[:, ic]) / 2; e['tp'] += (eb[:, it] - eb[:, ip]) / 2
    it, ic, ip = val(t, slice(None)).argmin(), c.mean(axis=1).argmin(), int(m[0])
    differ.append((it != ic, it != ip, ic != ip))
    for k, i in (('truth', it), ('count', ic), ('played', ip)):
        ft[k].append(f[i])
    ft['all'].append(f.mean(axis=0))
    for k in rows: rows[k].append(r[k])
    for k in ev: ev[k].append(e[k])
    meta.append((m[1], m[2], f[0, 7]))
rows = {k: np.array(v) for k, v in rows.items()}; meta = np.array(meta)
print('\n1. Points gained per decision (chosen on half the rollouts, judged on the other half of the truth rollouts)')
print('   truth choice vs counting choice :', ci(rows['tc']))
print('   truth choice vs HeuristicAgent  :', ci(rows['tp']))
print('   counting choice vs HeuristicAgent:', ci(rows['cp']))
d = np.array(differ).mean(axis=0)
print(f'   choices differ (all rollouts): truth/counting {d[0]:.2f}, truth/heuristic {d[1]:.2f}, counting/heuristic {d[2]:.2f}')
print('\n2. What changes after the discard: truth choice minus other choice (held-out truth rollouts)')
for k, name in (('tc', 'vs counting'), ('tp', 'vs heuristic')):
    a = np.array(ev[k]); print('  ', name)
    for i, e in enumerate(EV):
        print(f'      {e:9s} {ci(a[:, i])}')
print('\n3. The card chosen (means)')
print('   ' + ' ' * 9 + ''.join(f'{x:>16s}' for x in FN[:7]))
for k in ('truth', 'count', 'played', 'all'):
    a = np.array(ft[k]).mean(axis=0)
    print(f'   {k:9s}' + ''.join(f'{x:16.2f}' for x in a[:7]))
print('\n4. When (truth vs counting gain)')
for name, mask in (('round 0-2', meta[:, 0] <= 2), ('round 3-4', (meta[:, 0] >= 3) & (meta[:, 0] <= 4)), ('round 5-6', meta[:, 0] >= 5),
                   ('circuit <=3', meta[:, 1] <= 3), ('circuit 4-7', (meta[:, 1] >= 4) & (meta[:, 1] <= 7)), ('circuit >=8', meta[:, 1] >= 8),
                   ('next not down', meta[:, 2] == 0), ('next down', meta[:, 2] == 1)):
    if mask.sum() > 5:
        print(f'   {name:14s} n {mask.sum():4d}  truth-vs-counting {ci(rows["tc"][mask])}   truth-vs-heuristic {ci(rows["tp"][mask])}')
# 5. regression with position fixed effects: what a link is worth, per candidate
def fe_reg(y_of, cols, events=False):
    X, Y, G = [], [], []
    for g, (t, c, f, m) in enumerate(P):
        x = f[:, cols].astype(float); y = y_of(t, c)
        X.append(x - x.mean(axis=0)); Y.append(y - y.mean()); G.append(np.full(len(y), g))
    X, Y, G = np.vstack(X), np.concatenate(Y), np.concatenate(G)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    res = Y - X @ b; XtX = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[G == g].T @ res[G == g], X[G == g].T @ res[G == g]) for g in range(len(P)))
    return b, np.sqrt(np.diag(XtX @ meat @ XtX))
cols = [0, 1, 2, 3, 4, 5, 6]
print('\n5. Value of a discard regressed on the card (position fixed effects; points, lower is better for seat 0)')
for name, y in (('truth value', lambda t, c: (t[0] - t[1]).mean(axis=1)), ('counting value', lambda t, c: c.mean(axis=1)),
                ('truth: my points', lambda t, c: t[0].mean(axis=1)), ('truth: opp points', lambda t, c: t[1].mean(axis=1)),
                ('truth: next pts', lambda t, c: t[7].mean(axis=1)),
                ('truth: taken', lambda t, c: t[2].mean(axis=1)), ('truth: may_i', lambda t, c: t[3].mean(axis=1))):
    b, se = fe_reg(y, cols)
    print(f'   {name:18s}' + ''.join(f'  {FN[i]} {b[k]:+.2f}±{1.96 * se[k]:.2f}' for k, i in enumerate(cols)))
print('   by next player down (truth value): ')
for dn in (0, 1):
    keep = [p for p in P if p[2][0, 7] == dn]; full = P; P = keep
    b, se = fe_reg(lambda t, c: (t[0] - t[1]).mean(axis=1), cols)
    print(f'      next down={dn} n={len(keep)}' + ''.join(f'  {FN[i]} {b[k]:+.2f}±{1.96 * se[k]:.2f}' for k, i in enumerate(cols)))
    P = full
# 6. can a cheap correction recover the gain? counting value + beta * next-player links (5-fold by position)
gain = np.zeros(n); rng = np.random.default_rng(0); fold = rng.permutation(n) % 5
for k in range(5):
    full = P; P = [p for i, p in enumerate(full) if fold[i] != k]
    b, _ = fe_reg(lambda t, c: (t[0] - t[1]).mean(axis=1) - c.mean(axis=1), [4, 5, 6])
    P = full
    for i in np.where(fold == k)[0]:
        t, c, f, m = P[i]
        for a, h in halves:
            ic = c[:, a].mean(axis=1).argmin(); ix = (c[:, a].mean(axis=1) + f[:, [4, 5, 6]] @ b).argmin()
            j = val(t, h); gain[i] += (j[ic] - j[ix]) / 2
print('\n6. Counting rollouts plus a fitted term for the next player\'s real links (cross-validated): gain over counting', ci(gain))
print('   coefficients (last fold): next same rank, run1, run2 =', np.round(b, 2))
