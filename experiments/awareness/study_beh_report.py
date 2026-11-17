import sys
import numpy as np
z, b = np.load(sys.argv[1]), np.load(sys.argv[2]); n = int(z['n'])
key = {(b[f'f{k}'].tobytes(), b[f'm{k}'].astype(np.int64).tobytes()): k for k in range(int(b['n']))}
P = []
for k in range(n):
    q = key.get((z[f'f{k}'].tobytes(), z[f'm{k}'].astype(np.int64).tobytes()))
    if q is not None:
        t = z[f't{k}']
        P.append((t[0] - t[1], z[f'c{k}'], b[f'bt{q}'], b[f'bc{q}'], int(z[f'm{k}'][0]), int(z[f'm{k}'][2])))
print(len(P), 'of', n, 'positions matched')
N = P[0][0].shape[1]; H = N // 2
halves = [(slice(0, H), slice(H, N)), (slice(H, N), slice(0, H))]
def ci(x):
    x = np.asarray(x, float); return f'{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}'
names = ('exact truth', 'exact counting', 'behaviour truth', 'behaviour counting', 'heuristic')
val = {k: np.zeros(len(P)) for k in names}; pick = {k: [] for k in names}
for i, (t, c, bt, bc, played, circ) in enumerate(P):
    for a, h in halves:
        j = t[:, h].mean(axis=1)
        for k, src in zip(names, (t, c, bt, bc, None)):
            val[k][i] += j[played if src is None else src[:, a].mean(axis=1).argmin()] / 2
    for k, src in zip(names, (t, c, bt, bc, None)):
        pick[k].append(played if src is None else src.mean(axis=1).argmin())
print('Choice made on 100 rollouts, judged on exact-policy truth rollouts it did not use. Points gained per decision:')
for x, y in (('exact truth', 'exact counting'), ('behaviour truth', 'behaviour counting'), ('behaviour truth', 'exact counting'),
             ('exact truth', 'behaviour truth'), ('exact counting', 'behaviour counting'),
             ('exact truth', 'heuristic'), ('exact counting', 'heuristic'), ('behaviour truth', 'heuristic'), ('behaviour counting', 'heuristic')):
    print(f'   {x:18s} over {y:18s} {ci(val[y] - val[x])}')
circ = np.array([p[5] for p in P])
print('Behaviour truth over behaviour counting, by circuit:')
for nm, m in (('<=3', circ <= 3), ('4-7', (circ >= 4) & (circ <= 7)), ('>=8', circ >= 8)):
    print(f'   {nm:4s} n {m.sum():3d}  {ci((val["behaviour counting"] - val["behaviour truth"])[m])}')
print('Same card chosen (all rollouts):')
for x, y in (('exact truth', 'behaviour truth'), ('exact truth', 'exact counting'), ('behaviour truth', 'behaviour counting'), ('exact counting', 'behaviour counting')):
    print(f'   {x:18s} and {y:18s} {np.mean(np.array(pick[x]) == np.array(pick[y])):.2f}')
print('Mean predicted value of own choice (points): ' + ', '.join(
    f'{k} {np.mean([s.mean(axis=1).min() for s in [p[i] for p in P]]):+.1f}' for i, k in enumerate(names[:4])))
