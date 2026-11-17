"""Rebuild the first study's positions; record the EV agent's outlook for every candidate discard."""
import random, sys
from multiprocessing import Pool
import numpy as np
import behaviour
from agents import ProbabilisticAgent
from actions import Discard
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
        if i == 0 and state == 'discard_phase' and not ctx.players[0].is_down and rng.random() < 0.04:
            own, nxt = ctx.players[0].private_hand, ctx.players[1].private_hand
            lo, ln = behaviour.link_counts(own), behaviour.link_counts(nxt)
            view = PlayerView(ctx, 0)
            pick = agent.select_action(state, view, legal)
            base = agent._outlook(own, view, 0)
            feats, ev = [], []
            for a in legal:
                s, r = int(a.suit), int(a.rank) % 13
                feats.append((ctx.config.card_penalty(a.rank), lo[0, s, r] - 1, lo[1, s, r], lo[2, s, r],
                              ln[0, s, r], ln[1, s, r], ln[2, s, r], float(ctx.players[1].is_down)))
                h = own.copy(); remove_card(h, int(a.suit), int(a.rank))
                o = agent._outlook(h, view, 0)
                ev.append((o['ev'], o['p_win'], o['p_lose'], o['p_out']))
            out.append((np.array(feats, dtype=np.float32), np.array([legal.index(action), ctx.current_round_idx, ctx.current_circuit]),
                        np.array(ev), legal.index(pick), base['p_win']))
        eng.apply(action)
    return out

if __name__ == '__main__':
    z = np.load(sys.argv[1]); n = int(z['n'])
    with Pool(15) as p:
        rows = [r for g in p.map(play, range(83000, 83100)) for r in g]
    key = {(f.tobytes(), m.astype(np.int64).tobytes()): (e, pk, pw) for f, m, e, pk, pw in rows}
    data, hit = {}, 0
    for k in range(n):
        got = key.get((z[f'f{k}'].tobytes(), z[f'm{k}'].astype(np.int64).tobytes()))
        if got is not None:
            hit += 1; data[f'e{k}'], data[f'p{k}'] = got[0], np.array([got[1], got[2]])
    np.savez_compressed(sys.argv[2], **data)
    print(len(rows), 'rebuilt;', hit, 'of', n, 'matched')
