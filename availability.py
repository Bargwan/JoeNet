"""
The availability model (bayesian_agent_theory.md, Section 4): the chance of
completing the round objective, worked out from where each needed card is and
the routes by which it can reach the player.

Routes, per turn: the upstream player's discard (the player sees it first, and it
is often the card they just drew from the stock), a
stock draw (when the discard isn't wanted), other opponents' discards via May-I
(if no one takes or calls for them first), and the May-I's own stock card. How
many turns are left comes from a table measured from games
(measure_availability.py), so the chance of the round ending first is built in.

Where cards are, and how players behave, comes from a belief (belief_state.py):
where the unseen copies are (`locate`), how likely each opponent is to let each
card go (`let_go`), and how likely each player is to take or May-I it
(`take_chance`, `may_i_chance`). With the counting-only belief, an opponent's
discard is a random unseen card and players take cards at the measured average
rates; a truth or inferred belief can answer from each player's hand.
"""
import functools
import json
import os

import numpy as np

PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'availability_params.json')


@functools.lru_cache(maxsize=1)
def load_params():
    """The measured parameters (see measure_availability.py)."""
    with open(PARAMS_FILE) as f:
        params = json.load(f)
    params['turns_left'] = {int(n): {int(r): np.array(rows) for r, rows in by_round.items()}
                            for n, by_round in params['turns_left'].items()}
    for key in ('take_rate', 'may_i_rate', 'run_end_rate', 'drawn_discard_rate'):
        if key not in params:
            continue
        params[key] = {int(n): {int(r): v for r, v in by_round.items()}
                       for n, by_round in params[key].items()}
    return params


def turns_left(num_players, round_idx, circuit, extra_turns=0):
    """P(k): the chance the player gets exactly k more turns this round (k = 0, 1, ...)."""
    rows = load_params()['turns_left'][num_players][round_idx]
    dist = rows[min(circuit, len(rows) - 1)]
    if extra_turns:
        dist = np.concatenate([np.zeros(extra_turns), dist])
    return dist


class Availability:
    """
    For one hand: the chance of getting at least one copy of each card within k
    turns (`have_one[s, r, k]`), and of getting enough copies of a rank for a set.
    """

    def __init__(self, view, belief, hand, wanted, extra_turns=0, take=None):
        """
        view: the player's PlayerView; belief: its BeliefState; hand: the 4 x 14
        hand being evaluated (it may differ from the real hand); wanted: a 4 x 13
        mask of cards that fit the player's partial melds (for how often a May-I is
        called, and, without `take`, how often the upstream discard is taken).
        take: a 4 x 13 mask of the cards the player would take from the upstream
        player instead of drawing from the stock. Without it, the player is taken
        to take any wanted card, which overstates its pickups about threefold.
        """
        params = load_params()
        n = view.num_players
        me = view.player_idx
        round_idx = view.current_round_idx
        alpha = params['take_rate'][n][round_idx]
        beta = params['may_i_rate'][n][round_idx]

        self.p_turns = turns_left(n, round_idx, view.current_circuit, extra_turns)
        ks = np.arange(len(self.p_turns), dtype=float)

        # Copies the player could still get: unseen, less cards this hand adds
        # (drawn in a look-ahead); cards it drops go to the discard pile, so they
        # don't become available again.
        own = view.me.private_hand[:, :13].astype(float)
        added = np.clip(hand[:, :13] - own, 0, None)
        unseen = np.clip(belief.unseen[:, :13] - added, 0, None)
        self.copies = unseen

        # Where those copies are: each opponent's unknown cards and the stock
        where = belief.locate(unseen)
        in_stock = where[belief.stock]
        stock_draw = in_stock / in_stock.sum() if in_stock.sum() > 0 else in_stock

        thrown_back = params['drawn_discard_rate'][n][round_idx]

        def discard_chance(j):
            """
            The chance opponent j's discard is each card. On a turn they draw from
            the stock (when they don't take the top discard), they throw back the
            card they drew at the measured rate; otherwise they let go of a card
            from their hand. (With the counting belief both are in proportion to
            the unseen cards, so the split changes nothing.)
            """
            hand_part = where[j] * belief.let_go(j)
            hand_total = hand_part.sum()
            if hand_total <= 0:
                return stock_draw
            if in_stock.sum() <= 0:     # nothing unseen left to draw
                return hand_part / hand_total
            drew = 1.0 - alpha
            back = drew * thrown_back[int(players[j].is_down)]
            return back * stock_draw + (1.0 - back) * hand_part / hand_total

        players = view.players
        upstream = (me - 1) % n
        q_up = discard_chance(upstream)
        if take is None:   # takes any wanted card (and counts any card it is offered)
            took_upstream = min(1.0, float((q_up * wanted).sum()))
            q_take = q_up
        else:              # takes the cards in `take` only
            q_take = q_up * take
            took_upstream = min(1.0, float(q_take.sum()))
        q_stock = (1.0 - took_upstream) * stock_draw
        per_turn = q_take + q_stock

        # May-Is: other opponents' discards that the active player doesn't take and
        # no one ahead in the queue calls for
        may_is_left = 0
        q_may = np.zeros((4, 13))
        if not view.me.is_down:
            may_is_left = max(0, view.config.max_may_is - players[me].may_is_used)
        if may_is_left:
            for j in range(n):
                if j in (me, upstream):
                    continue
                # the active player (after j) declines it
                reach = 1.0 - belief.take_chance((j + 1) % n, alpha)
                m = (j + 2) % n
                while m != me:
                    if m != j and not players[m].is_down \
                            and players[m].may_is_used < view.config.max_may_is:
                        reach *= 1.0 - belief.may_i_chance(m, beta)
                    m = (m + 1) % n
                q_may += discard_chance(j) * reach
        calls_per_turn = float((q_may * wanted).sum())

        # Expected copies of each card arriving within k turns. May-I chances (a
        # discard and a blind stock card per call) stop once the May-Is run out.
        if calls_per_turn > 0:
            may_scale = np.minimum(ks * calls_per_turn, may_is_left) / calls_per_turn
        else:
            may_scale = np.zeros_like(ks)
        q_may_total = q_may * wanted + calls_per_turn * stock_draw
        arrivals = (per_turn[:, :, None] * ks[None, None, :]
                    + q_may_total[:, :, None] * may_scale[None, None, :])
        self.arrivals = np.where(self.copies[:, :, None] > 0, arrivals, 0.0)
        # Per-turn chances by route (for diagnostics): the upstream discard, a stock
        # draw, a May-I discard and a May-I's stock card; May-I routes scale by may_scale
        self.routes = {'upstream discard': q_take, 'stock': q_stock, 'May-I discard': q_may * wanted,
                       'May-I stock card': calls_per_turn * stock_draw}
        self.may_scale = may_scale
        self.have_one = 1.0 - np.exp(-self.arrivals)
        # The most cards the player can gain within k turns: one per turn, two per May-I
        self.card_budget = ks + 2 * np.minimum(may_is_left, ks)

    def run_chance(self, suit, positions):
        """P_k: the chance of getting every missing card of a run (positions 0-13)."""
        result = np.ones(len(self.p_turns))
        for pos in positions:
            result = result * self.have_one[suit, pos % 13]
        return result

    def set_chance(self, rank, needed):
        """P_k: the chance of getting at least `needed` (0-2) more copies of a rank."""
        if needed <= 0:
            return np.ones(len(self.p_turns))
        copies = self.copies[:, rank][:, None]
        rate = self.arrivals[:, rank]                     # expected arrivals per suit
        none = np.exp(-rate.sum(axis=0))                  # no copy at all
        if needed == 1:
            return 1.0 - none
        # Each copy arrives with chance pi = 1 - exp(-rate / copies)
        with np.errstate(divide='ignore', invalid='ignore'):
            pi = np.where(copies > 0, 1.0 - np.exp(-rate / np.maximum(copies, 1)), 0.0)
            ratio = np.where(pi < 1.0, copies * pi / (1.0 - pi), 0.0)
        exactly_one = none * ratio.sum(axis=0)
        return np.clip(1.0 - none - exactly_one, 0.0, 1.0)

    # --- Any meld, not just the planned ones ---

    def _present(self, hand):
        """P_k that each card is held by then: 1 if held now, else have_one (4 x 14 x K)."""
        present = np.concatenate([self.have_one, self.have_one[:, :1]], axis=1)  # Ace high
        held = hand > 0
        return np.where(held[:, :, None], 1.0, present)

    def runs_chance(self, hand, needed):
        """
        P_k of holding `needed` separate 4-card runs by then, counting every run the
        cards could make: in each suit, the number of separate 4-card runs among
        the cards present (each card present independently), then the suits combined.
        All four suits are worked out together.
        """
        if needed <= 0:
            return np.ones(len(self.p_turns))
        present = self._present(hand)
        K = len(self.p_turns)
        # state[suit, count, streak]: runs completed in the suit, current streak length
        state = np.zeros((4, needed + 1, 4, K))
        state[:, 0, 0] = 1.0
        for pos in range(14):
            p = present[:, pos][:, None, :]
            new = np.zeros_like(state)
            new[:, :, 0] += state.sum(axis=2) * (1 - p)          # gap: streak resets
            for streak in range(3):
                new[:, :, streak + 1] += state[:, :, streak] * p
            done = state[:, :, 3] * p                            # a 4th card: one more run
            new[:, 1:, 0] += done[:, :-1]
            new[:, needed, 0] += done[:, needed]
            state = new
        per_suit = state.sum(axis=2)
        total = np.zeros((needed + 1, K))
        total[0] = 1.0
        for suit in range(4):
            combined = np.zeros_like(total)
            for a in range(needed + 1):
                for b in range(needed + 1):
                    combined[min(needed, a + b)] += total[a] * per_suit[suit, b]
            total = combined
        return total[needed]

    def sets_chance(self, hand, needed):
        """
        P_k of holding `needed` sets (3 of a rank) by then, counting every rank.
        All thirteen ranks are worked out together.
        """
        if needed <= 0:
            return np.ones(len(self.p_turns))
        K = len(self.p_turns)
        held = np.minimum(3, hand[:, :13].sum(axis=0).astype(int))
        count = np.zeros((13, 4, K))   # copies of each rank by then, capped at 3
        count[np.arange(13), held] = 1.0
        for suit in range(4):
            copies = self.copies[suit].astype(int)
            with np.errstate(divide='ignore', invalid='ignore'):
                pi = 1.0 - np.exp(-self.arrivals[suit] / copies[:, None])
            for c in range(int(copies.max(initial=0))):
                more = copies > c
                p = pi[more][:, None, :]
                old = count[more]
                new = old * (1 - p)
                new[:, 1:] += old[:, :-1] * p
                new[:, 3] += old[:, 3] * p[:, 0]
                count[more] = new
        got = count[:, 3]
        complete = np.zeros((needed + 1, K))
        complete[0] = 1.0
        for rank in range(13):
            new = complete * (1 - got[rank])
            new[1:] += complete[:-1] * got[rank]
            new[needed] += complete[needed] * got[rank]
            complete = new
        return complete[needed]


# --- Run ends: how cards become placeable later ---

def _position_rank(pos):
    """The rank (0-12) of a run position (0-13; both 0 and 13 are the Ace)."""
    return pos % 13


def open_run_ends(runs):
    """
    For every open end of every table run: (suit, the card that fits it now, the
    card after that or None), as (suit, rank) pairs. `runs` are TableRuns.
    """
    ends = []
    for run in runs:
        suit, low, high = int(run.suit), int(run.low), int(run.high)
        if low >= 1:
            beyond = (suit, _position_rank(low - 2)) if low >= 2 else None
            ends.append(((suit, _position_rank(low - 1)), beyond))
        if high <= 12:
            beyond = (suit, _position_rank(high + 2)) if high <= 11 else None
            ends.append(((suit, _position_rank(high + 1)), beyond))
    return ends


def poisson_at_least(mean, n):
    """P(Poisson(mean) >= n)."""
    if n <= 0:
        return 1.0
    term = np.exp(-mean)
    below = term
    for i in range(1, n):
        term *= mean / i
        below += term
    return max(0.0, 1.0 - below)


def down_opponent_threat(hand_size, key_share, unlocked_mean, chain):
    """
    The chance a down opponent holding `hand_size` cards goes out on their next
    turn: they must place all but one of their cards plus their draw. Their draw
    is placeable with chance `key_share`; X of their held cards (Poisson with
    mean `unlocked_mean`) have been unlocked by run extensions since they last
    played; and each run card placed opens the next, which they hold with chance
    `chain`.
    """
    if hand_size <= 0:
        return 1.0
    h = hand_size
    total = 0.0
    p_x = np.exp(-unlocked_mean)  # P(X = 0)
    for x in range(h + 1):
        if x > 0:
            p_x *= unlocked_mean / x
        p_x_capped = p_x if x < h else poisson_at_least(unlocked_mean, h)
        # The draw is placeable: h - 1 more cards must follow
        drawn = chain ** max(0, h - 1 - x)
        # It isn't: the unlocked cards (if any) must start the chain, and h must go
        not_drawn = chain ** max(0, h - x) if x > 0 else 0.0
        total += p_x_capped * (key_share * drawn + (1 - key_share) * not_drawn)
    return min(1.0, total)
