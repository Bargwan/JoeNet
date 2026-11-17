import sys
import numpy as np
z, b, y = (np.load(a) for a in sys.argv[1:4]); n = int(z['n'])
def index(d):
    return {(d[f'f{k}'].tobytes(), d[f'm{k}'].astype(np.int64).tobytes()): k for k in range(int(d['n']))}
ib, iy = index(b), index(y)
P = []
for k in range(n):
    key = (z[f'f{k}'].tobytes(), z[f'm{k}'].astype(np.int64).tobytes())
    if key in ib and key in iy:
        t = z[f't{k}']
        P.append(dict(judge=t[0] - t[1], truth=b[f'bt{ib[key]}'], counting=b[f'bc{ib[key]}'], belief=y[f'bt{iy[key]}'],
                      pinned=y[f'bc{iy[key]}'], played=int(z[f'm{k}'][0]), circuit=int(z[f'm{k}'][2])))
print(len(P), 'of', n, 'positions matched')
N = P[0]['judge'].shape[1]; H = N // 2
halves = [(slice(0, H), slice(H, N)), (slice(H, N), slice(0, H))]
def ci(x):
    x = np.asarray(x, float); return f'{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}'
names = ('truth', 'belief', 'pinned', 'counting', 'heuristic')
val = {k: np.zeros(len(P)) for k in names}
for i, p in enumerate(P):
    for a, h in halves:
        j = p['judge'][:, h].mean(axis=1)
        for k in names:
            val[k][i] += j[p['played'] if k == 'heuristic' else p[k][:, a].mean(axis=1).argmin()] / 2
print('All with behaviour-model opponents; choice on 100 rollouts, judged on exact-code truth rollouts. Points gained per decision:')
for x, w in (('truth', 'counting'), ('belief', 'counting'), ('pinned', 'counting'), ('belief', 'pinned'), ('truth', 'belief'),
             ('truth', 'heuristic'), ('belief', 'heuristic'), ('pinned', 'heuristic'), ('counting', 'heuristic')):
    print(f'   {x:9s} over {w:9s} {ci(val[w] - val[x])}')
circ = np.array([p['circuit'] for p in P])
print('By circuit: belief over counting | truth over counting')
for nm, m in (('<=3', circ <= 3), ('4-7', (circ >= 4) & (circ <= 7)), ('>=8', circ >= 8)):
    print(f'   {nm:4s} n {m.sum():3d}  {ci((val["counting"] - val["belief"])[m])} | {ci((val["counting"] - val["truth"])[m])}')
pick = {k: np.array([p[k].mean(axis=1).argmin() for p in P]) for k in names[:4]}
print('Same card chosen (all rollouts): ' + ', '.join(f'{a}/{c} {np.mean(pick[a] == pick[c]):.2f}'
      for a, c in (('truth', 'belief'), ('truth', 'counting'), ('belief', 'counting'), ('belief', 'pinned'))))
