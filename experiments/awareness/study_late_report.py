import sys
import numpy as np
z = np.load(sys.argv[1]); n = int(z['n'])
ARMS = ('judge', 'truth', 'belief', 'pinned', 'counting')
V = [z[f'v{k}'] for k in range(n)]; M = np.array([z[f'm{k}'] for k in range(n)])
N = V[0].shape[2]; H = N // 2
def ci(x):
    x = np.asarray(x, float); return f'{x.mean():+.2f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f}'
val = {}
for k, a in enumerate(ARMS[1:], 1):
    val[a] = np.array([v[0].mean(axis=1)[v[k].mean(axis=1).argmin()] for v in V])
val['heuristic'] = np.array([v[0].mean(axis=1)[int(m[0])] for v, m in zip(V, M)])
# exact truth, cross-fitted on the judge's own halves
val['exact truth'] = np.array([(v[0][:, H:].mean(axis=1)[v[0][:, :H].mean(axis=1).argmin()]
                                + v[0][:, :H].mean(axis=1)[v[0][:, H:].mean(axis=1).argmin()]) / 2 for v in V])
print(n, 'positions;', N, 'rollouts per candidate per arm; candidates', round(np.mean([v.shape[1] for v in V]), 1),
      '; circuits', int(M[:, 2].min()), '-', int(M[:, 2].max()))
def block(label, m):
    print(f'{label} (n {m.sum()}): points gained per decision')
    for x, w in (('truth', 'counting'), ('belief', 'counting'), ('pinned', 'counting'), ('belief', 'pinned'), ('truth', 'belief'),
                 ('exact truth', 'counting'), ('truth', 'heuristic'), ('belief', 'heuristic'), ('counting', 'heuristic')):
        print(f'   {x:11s} over {w:9s} {ci((val[w] - val[x])[m])}')
block('All', np.ones(n, bool))
c = M[:, 2]
for nm, m in (('circuit 6-7', c <= 7), ('circuit 8-10', (c >= 8) & (c <= 10)), ('circuit 11+', c >= 11),
              ('no opponent down', M[:, 3] == 0), ('an opponent down', M[:, 3] > 0)):
    if m.sum() > 10:
        print(f'{nm:17s} n {m.sum():3d}  belief over counting {ci((val["counting"] - val["belief"])[m])} | truth over counting {ci((val["counting"] - val["truth"])[m])}')
pick = {a: np.array([v[k].mean(axis=1).argmin() for v in V]) for k, a in enumerate(ARMS)}
print('Same card chosen: ' + ', '.join(f'{a}/{b} {np.mean(pick[a] == pick[b]):.2f}' for a, b in
      (('truth', 'belief'), ('truth', 'counting'), ('belief', 'counting'), ('belief', 'pinned'), ('judge', 'truth'), ('judge', 'belief'))))
