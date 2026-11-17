"""Rebuild the study's positions (same seeds) and add, per candidate, where its linking cards are."""
import random, sys
from multiprocessing import Pool
import numpy as np
import behaviour
from fast_engine import JoeEngine as FastEngine
from game_context import GameContext
from rollout_lib import HeuristicPolicy

def grid(cards):
    g = np.zeros((4, 14))
    for c in cards:
        if int(c.rank) < 13 and int(c.suit) < 4:
            g[int(c.suit), int(c.rank)] += 1
    return g

def play(seed):
    policy = HeuristicPolicy(seed)
    ctx = GameContext(num_players=4, seed=seed)
    eng = FastEngine(ctx); eng.advance()
    rng = random.Random(seed); out = []
    while (d := eng.decider()) is not None:
        state, i = d
        legal = ctx.legal_actions(i, state)
        action = policy.act(ctx, state, i, legal)
        if i == 0 and state == 'discard_phase' and not ctx.players[0].is_down and rng.random() < 0.04:
            own, nxt = ctx.players[0].private_hand, ctx.players[1].private_hand
            lo, ln = behaviour.link_counts(grid(own)) if False else behaviour.link_counts(own), behaviour.link_counts(nxt)
            places = [behaviour.link_counts(x) for x in
                      (grid(ctx.deck), ctx.players[3].private_hand, ctx.players[1].private_hand + ctx.players[2].private_hand)]
            feats, extra = [], []
            for a in legal:
                s, r = int(a.suit), int(a.rank) % 13
                feats.append((ctx.config.card_penalty(a.rank), lo[0, s, r] - 1, lo[1, s, r], lo[2, s, r],
                              ln[0, s, r], ln[1, s, r], ln[2, s, r], float(ctx.players[1].is_down)))
                extra.append([p[k, s, r] for p in places for k in (0, 1, 2)])
            out.append((np.array(feats, dtype=np.float32), np.array(extra, dtype=np.float32),
                        np.array([legal.index(action), ctx.current_round_idx, ctx.current_circuit]),
                        len(ctx.deck), int(sum(ctx.players[j].private_hand.sum() for j in (1, 2, 3)))))
        eng.apply(action)
    return out

if __name__ == '__main__':
    z = np.load(sys.argv[1]); n = int(z['n'])
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(83000, 83100)) for r in g]
    key = {(f.tobytes(), m.tobytes()): (x, st, hd) for f, x, m, st, hd in rows}
    data, hit = {}, 0
    for k in range(n):
        got = key.get((z[f'f{k}'].tobytes(), z[f'm{k}'].astype(rows[0][2].dtype).tobytes()))
        if got is not None:
            hit += 1; data[f'x{k}'] = got[0]; data[f's{k}'] = np.array(got[1:])
    np.savez_compressed(sys.argv[2], **data)
    print(len(rows), 'rebuilt;', hit, 'of', n, 'matched')
