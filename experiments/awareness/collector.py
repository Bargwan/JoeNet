"""
Opponents' coming melds, stages A-E (results in bayesian_agent_theory.md, Section 8):
  A  CollectorAgent: collect for them once holding the objective (described below)
  B  CollectorAgent(before_tol): before the objective, throw cards that won't fit theirs
  C  CollectorAgent(seed_tol): throw the card an opponent is one short of
  D  LayoffPlanAgent: plan the hand with cards that fit theirs partly free (weight w);
     PublicLayoffAgent and LayoffHeuristicAgent: the same from public information
  E  UpstreamContestAgent: steer away from what the upstream player collects

Stage A, collecting for opponents' melds (OpenHandAgent, experiment only). Once the agent holds
its objective (or is down), a card that will fit a meld an opponent who isn't down
yet will lay becomes worth keeping: when they go down it is a Key Card, so it can go
out with it. The OpenHandAgent sees their true hands, so this is a ceiling for the idea.
Cards that extend its own melds still come first.

  pickup:  if the EV choice is the stock, take the discard instead when it fits an
           opponent's future meld and doesn't extend its own, unless a stock draw is
           likely (chance >= `stock_bar`) to extend its own melds.
  discard: if the EV choice would throw such a card, throw the best-EV card that is
           neither one of those nor extends its own melds (if there is one).

Opponents' future melds, by `reach`:
  'complete': only an opponent whose hand already meets the objective: those melds.
  'partial':  also sets with two of a rank (if sets are needed) and three cards of a
              run (if runs are needed).

Matched deals, seat 0 against three HeuristicAgents, as in ablation_effect.py.
Usage: PYTHONPATH=.:experiments/awareness python experiments/awareness/collector.py N FIRST_SEED OUT.json kinds...
  kinds: open, complete, partial, partial_stock (partial with stock_bar 0.25), ...;
         KIND@hard plays it against three ProbabilisticAgents instead
"""
import json
import sys
from multiprocessing import Pool

from actions import Discard, GoDown, PickDiscard, PickStock
from agents import HeuristicAgent
import time

from ablation_effect import ci
from engine import JoeEngine
from game_context import GameContext
from player_view import PlayerView
from melds import find_melds
from agents import ProbabilisticAgent, _place_seq, _public_melds
from open_hand import OpenHandAgent
import numpy as np

from availability import Availability
from tensors import add_card, faces, remove_card


def _meld_fits(meld):
    """The cards ((suit, rank), rank 0-12) that would go on a meld once it is laid."""
    if meld[0] == 'set':
        return {(s, meld[1] % 13) for s in range(4)}
    _, suit, start = meld
    fits = set()
    if start > 0:
        fits.add((suit, (start - 1) % 13))
    if start + 4 <= 13:
        fits.add((suit, (start + 4) % 13))
    return fits


class CollectorAgent(OpenHandAgent):
    def __init__(self, *args, reach='complete', stock_bar=1.01, collect=True, before_tol=None,
                 seed_tol=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reach, self.stock_bar = reach, stock_bar
        self.collect, self.before_tol, self.seed_tol = collect, before_tol, seed_tol
        self.collected = 0

    # --- What fits where ---

    def _future_fits(self, view):
        """Cards that will fit melds the opponents who aren't down will lay (truth)."""
        req_sets, req_runs = view.objective
        fits = set()
        for i, p in enumerate(view.players):
            if i == view.player_idx or p.is_down:
                continue
            hand = self._game.players[i].private_hand
            melds = find_melds(hand, req_sets, req_runs)
            if melds is not None:
                for m in melds:
                    fits |= _meld_fits(m)
            elif self.reach == 'partial':
                if req_sets:
                    for rank in range(13):
                        if hand[:, rank].sum() >= 2:
                            fits |= {(s, rank) for s in range(4)}
                if req_runs:
                    for suit in range(4):
                        for low in range(12):
                            if all(hand[suit, low + k] > 0 for k in range(3)):
                                for r in (low - 1, low + 3):
                                    if 0 <= r <= 13:
                                        fits.add((suit, r % 13))
        return fits

    def _own_fits(self, view):
        """Cards that would go on its own melds (laid already, or to be laid)."""
        if view.me.is_down:
            return {(s, r) for s in range(4) for r in range(13) if view.is_key_card(s, r)}
        req_sets, req_runs = view.objective
        melds = find_melds(view.me.private_hand, req_sets, req_runs) or ()
        fits = set()
        for m in melds:
            fits |= _meld_fits(m)
        return fits | {(s, r) for s in range(4) for r in range(13) if view.is_key_card(s, r)}

    def _ready(self, view):
        return view.me.is_down or view.check_hand_objective(view.player_idx)

    # --- The two changed decisions ---

    def _decide(self, state_id, view, legal):
        action = super()._decide(state_id, view, legal)
        if not self._ready(view):
            if self.before_tol is not None and state_id == 'discard_phase' and isinstance(action, Discard):
                return self._keep_future_keys(view, action)
            return action
        if self.seed_tol is not None and state_id == 'discard_phase' and isinstance(action, Discard):
            return self._seed(view, action)
        if not self.collect:
            return action
        if state_id == 'pickup_decision' and action == PickStock() and PickDiscard() in legal:
            top = view.top_discard
            card = (int(top.suit), int(top.rank) % 13)
            own = self._own_fits(view)
            if card in self._future_fits(view) and card not in own:
                stock = self._make_belief(view).drawable()[:, :13]
                hits = sum(stock[s, r] for s, r in own)
                if stock.sum() == 0 or hits / stock.sum() < self.stock_bar:
                    self.collected += 1
                    return PickDiscard()
        if state_id == 'discard_phase' and isinstance(action, Discard):
            card = (int(action.suit), int(action.rank) % 13)
            future = self._future_fits(view)
            if card in future:
                own = self._own_fits(view)
                hand = view.me.private_hand
                best, best_ev = None, -float('inf')
                for c in view.me.hand_list:
                    key = (int(c.suit), int(c.rank) % 13)
                    if key in future or key in own:
                        continue
                    if not self._may_discard(hand, int(c.suit), int(c.rank), self._taken_this_turn):
                        continue
                    hypo = hand.copy()
                    remove_card(hypo, int(c.suit), int(c.rank))
                    if not view.me.is_down and find_melds(hypo, *view.objective) is None:
                        continue                        # never breaks its own objective
                    ev = self._evaluate_hand_state(hypo, view, view.player_idx)
                    if ev > best_ev:
                        best, best_ev = Discard(c.suit, c.rank), ev
                if best is not None:
                    return best
        return action


def _keep_future_keys_impl(self, view, action):
    """Stage B: before the objective, if the EV discard fits an opponent's future meld, throw
    instead a card that doesn't, when it costs at most `before_tol` EV (a tie-break only)."""
    card = (int(action.suit), int(action.rank) % 13)
    future = self._future_fits(view)
    if card not in future:
        return action
    hand = view.me.private_hand
    evs, cards = {}, {}
    for c in view.me.hand_list:
        s, r = int(c.suit), int(c.rank)
        if (s, r) in evs or not self._may_discard(hand, s, r, self._taken_this_turn):
            continue
        hypo = hand.copy()
        remove_card(hypo, s, r)
        evs[(s, r)] = self._evaluate_hand_state(hypo, view, view.player_idx)
        cards[(s, r)] = c
    best = max(evs.values())
    dead = [(ev, sr) for sr, ev in evs.items() if (sr[0], sr[1] % 13) not in future and ev >= best - self.before_tol]
    if not dead:
        return action
    self.collected += 1
    c = cards[max(dead)[1]]
    return Discard(c.suit, c.rank)


CollectorAgent._keep_future_keys = _keep_future_keys_impl


def _seeds(view, game, hand):
    """Stage C: cards (suit, rank) whose discard would complete a meld an opponent who
    isn't down is one card short of, when we hold another card that would then go on it."""
    req_sets, req_runs = view.objective
    out = set()
    for i, p in enumerate(view.players):
        if i == view.player_idx or p.is_down:
            continue
        opp = game.players[i].private_hand
        if req_sets:
            for r in range(13):
                if opp[:, r].sum() == 2 and hand[:, r].sum() >= 2:
                    out |= {(s, r) for s in range(4) if hand[s, r] > 0}
        if req_runs:
            for suit in range(4):
                for low in range(11):                     # window low..low+3 (column 13 is the high Ace)
                    window = [low + k for k in range(4)]
                    missing = [c for c in window if opp[suit, c] == 0]
                    if len(missing) != 1 or hand[suit, missing[0]] == 0:
                        continue
                    ends = [c for c in (low - 1, low + 4) if 0 <= c <= 13]
                    if any(hand[suit, c] > 0 for c in ends):
                        out.add((suit, missing[0] % 13))
    return out


def _seed_impl(self, view, action):
    """Once it holds its objective (or is down): throw a seed card when it costs at most
    `seed_tol` EV, so an opponent completes the meld and our other cards go on it."""
    hand = view.me.private_hand
    seeds = _seeds(view, self._game, hand)
    if not seeds or (int(action.suit), int(action.rank) % 13) in seeds:
        return action
    best_ev = self._evaluate_hand_state(_without(hand, action), view, view.player_idx)
    pick, pick_ev = None, -float('inf')
    for c in view.me.hand_list:
        s, r = int(c.suit), int(c.rank)
        if (s, r % 13) not in seeds or not self._may_discard(hand, s, r, self._taken_this_turn):
            continue
        hypo = _without(hand, c)
        if not view.me.is_down and find_melds(hypo, *view.objective) is None:
            continue
        ev = self._evaluate_hand_state(hypo, view, view.player_idx)
        if ev >= best_ev - self.seed_tol and ev > pick_ev:
            pick, pick_ev = c, ev
    if pick is None:
        return action
    self.collected += 1
    return Discard(pick.suit, pick.rank)


def _without(hand, card):
    hypo = hand.copy()
    remove_card(hypo, int(card.suit), int(card.rank))
    return hypo


CollectorAgent._seed = _seed_impl


class LayoffPlanMixin:
    """
    Stage D (anticipating, from the truth). Cards that will go on the melds opponents
    who aren't down are going to lay count as free (weight `w`): not deadwood. Each
    hand is judged by the better of two plans:
      1. the usual plan for the objective, with such cards outside it free;
      2. the objective planned without those cards, so a meld that would lay off
         on an opponent's is kept as lay-offs and the objective built from the rest.
    `reach`: 'complete' (only opponents whose hand meets the objective) or
    'partial' (also pairs and 3-card runs).
    """

    def __init__(self, *args, reach='partial', w=1.0, rerank=True, source='truth', **kwargs):
        super().__init__(*args, **kwargs)
        self.reach, self.w, self.rerank, self.source = reach, w, rerank, source
        self.collected = 0          # decisions where plan 2 won (for the report)

    def _opp_melds(self, view):
        facts = self._view_facts(view)
        if 'opp_melds' not in facts:
            req_sets, req_runs = view.objective
            set_ranks, runs = set(), []
            for i, p in enumerate(view.players):
                if i == view.player_idx or p.is_down:
                    continue
                if self.source == 'public':
                    ranks, rs = _public_melds(view, i, req_sets, req_runs)
                    set_ranks |= ranks
                    runs += rs
                    continue
                hand = self._game.players[i].private_hand
                melds = find_melds(hand, req_sets, req_runs)
                if melds is not None:
                    for m in melds:
                        if m[0] == 'set':
                            set_ranks.add(m[1] % 13)
                        else:
                            runs.append((m[1], m[2], m[2] + 3))
                elif self.reach == 'partial':
                    if req_sets:
                        set_ranks |= {r for r in range(13) if hand[:, r].sum() >= 2}
                    if req_runs:
                        for suit in range(4):
                            for low in range(12):
                                if all(hand[suit, low + k] > 0 for k in range(3)):
                                    runs.append((suit, low, low + 2))
            facts['opp_melds'] = (frozenset(set_ranks), tuple(runs))
        return facts['opp_melds']

    def _free(self, view, cards):
        set_ranks, runs = self._opp_melds(view)
        if not set_ranks and not runs:
            return np.zeros((4, 14), dtype=np.int8)
        return _place_seq(cards, set_ranks, runs)

    def _outlook(self, hand_tensor, view, player_idx, extra_turns=0):
        """As ProbabilisticAgent._outlook, with free cards and the second plan."""
        is_down = view.me.is_down
        plans = []
        if is_down:
            plans.append((1.0, np.zeros((4, 14), dtype=np.int8)))
        else:
            req_sets, req_runs = view.objective
            p, mask = self._find_best_seed_allocation(hand_tensor, req_sets, req_runs, view,
                                                      player_idx, extra_turns=extra_turns)
            plans.append((p, mask))
            free_all = self._free(view, hand_tensor) if self.rerank else None
            if free_all is not None and free_all.sum():
                rest = np.clip(hand_tensor - free_all, 0, None).astype(hand_tensor.dtype)
                p2, mask2 = self._find_best_seed_allocation(rest, req_sets, req_runs, view,
                                                            player_idx, extra_turns=extra_turns)
                plans.append((p2, mask2))
        weights = self._get_penalty_weights(view)
        total_hand_points = np.sum(hand_tensor * weights) * 100.0
        available = self._get_available_tensor(view, hand_tensor, player_idx)
        unknown = float(np.sum(available[:, :13]))
        avg_unknown_card_val = np.sum(available * weights) * 100.0 / max(1.0, unknown)
        drawable = self._get_drawable_tensor(view, hand_tensor)
        p_lose = self._calculate_avalanche_threat(view, player_idx, drawable,
                                                  float(np.sum(drawable[:, :13])))
        opponents_expected_penalty = 0.0
        for i, opp in enumerate(view.players):
            if i == player_idx:
                continue
            known = self._view_facts(view)['belief'].known_held(i)
            known_count = float(np.sum(known[:, :13]))
            if known_count > opp.hand_size:
                opponents_expected_penalty += opp.hand_size * avg_unknown_card_val
            else:
                opponents_expected_penalty += (np.sum(known * weights) * 100.0
                                               + (opp.hand_size - known_count)
                                               * avg_unknown_card_val)
        num_opponents = view.num_players - 1
        best = None
        for k, (p_win, slotted_mask) in enumerate(plans):
            slotted_mask = slotted_mask.copy()
            ace_max = np.maximum(slotted_mask[:, 0], slotted_mask[:, 13])
            slotted_mask[:, 0] = ace_max
            slotted_mask[:, 13] = ace_max
            deadwood = np.clip(hand_tensor - slotted_mask, 0, None)
            deadwood = deadwood - self._placeable_in_sequence(view, deadwood)
            free = self._free(view, deadwood)
            # free cards: a share w of them is expected to go on opponents' melds
            dead_eff = deadwood - self.w * free
            deadwood_points = np.sum(dead_eff * weights) * 100.0
            deadwood_cards = int(deadwood[:, :13].sum())
            turns_to_shed = (deadwood_cards - self.w * int(free[:, :13].sum())
                             - self._deadwood_unlocked(view, deadwood, deadwood_cards))
            p_out = p_win * (1.0 - p_lose) ** (self.survival_weight * max(0.0, turns_to_shed))
            current_penalty = deadwood_points if is_down else total_hand_points
            future_penalty = (p_win - p_out) * deadwood_points + (1.0 - p_win) * total_hand_points
            risk = self.risk_weight * num_opponents * (
                p_lose * current_penalty + (1.0 - p_lose) * future_penalty)
            reward = (1.0 - p_lose) * p_out * opponents_expected_penalty
            out = {'ev': reward - risk, 'p_win': p_win, 'p_lose': p_lose, 'p_out': p_out, 'plan': k}
            if best is None or out['ev'] > best['ev']:
                best = out
        return best

    def _decide(self, state_id, view, legal):
        action = super()._decide(state_id, view, legal)
        if (state_id == 'discard_phase' and not view.me.is_down
                and self._outlook(view.me.private_hand, view, view.player_idx)['plan'] == 1):
            self.collected += 1
        return action


class LayoffPlanAgent(LayoffPlanMixin, OpenHandAgent):
    pass


class PublicLayoffAgent(LayoffPlanMixin, ProbabilisticAgent):
    """Stage D for the Hard bot: opponents' melds from public information only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, source='public', **kwargs)


class LayoffHeuristicAgent(HeuristicAgent):
    """
    Stage D for the Easy bot, as a discard tie-break: a card that would go on a meld an
    opponent who isn't down seems to be building (from the cards they picked up, or
    with source='truth' their real hands) counts for (1 - w) of its penalty. Below
    w = 0.5 this only reorders cards of one penalty (2-7, 8-K, Aces): the one that
    fits is kept and another goes.
    """

    def __init__(self, *args, w=0.25, source='public', **kwargs):
        super().__init__(*args, **kwargs)
        self.w, self.source = w, source
        self.collected = 0

    def _fits(self, view):
        req_sets, req_runs = view.objective
        set_ranks, runs = set(), []
        for i, p in enumerate(view.players):
            if i == view.player_idx or p.is_down:
                continue
            if self.source == 'public':
                ranks, rs = _public_melds(view, i, req_sets, req_runs)
            else:
                ranks, rs = set(), []
                hand = view._ctx.players[i].private_hand
                if req_sets:
                    ranks = {r for r in range(13) if hand[:, r].sum() >= 2}
                if req_runs:
                    rs = [(suit, low, low + 2) for suit in range(4) for low in range(12)
                          if all(hand[suit, low + k] > 0 for k in range(3))]
            set_ranks |= ranks
            runs += rs
        return set_ranks, runs

    def _discard_options(self, view, hand, held, exclude=None):
        """The base options are the lowest-priority tie, all of one penalty. With
        w < 0.5 a fitting card still outranks any card of a lower penalty, so the
        discount only changes the choice within that tie: a card that doesn't fit goes."""
        options = super()._discard_options(view, hand, held, exclude)
        set_ranks, runs = self._fits(view)
        if not set_ranks and not runs:
            return options
        tensor = np.zeros((4, 14), dtype=np.int8)
        for c in options:
            add_card(tensor, int(c.suit), int(c.rank))
        free = _place_seq(tensor, frozenset(set_ranks), tuple(runs))
        fitting = [c for c in options if free[int(c.suit), int(c.rank) % 13] > 0]
        if fitting and len(fitting) < len(options):
            self.collected += 1
            return [c for c in options if c not in fitting]
        return options


class UpstreamContestAgent(OpenHandAgent):
    """
    Stage E (the open-hand ceiling): steer away from melds the upstream player (the one
    whose discards it sees first) is collecting, since they won't discard those cards.
    From the upstream player's real hand (while they aren't down), the cards they are
    keeping: pairs or more of a rank (if sets are needed) and cards in 4-card windows
    of a suit where they hold two or more (if runs are needed), with the windows'
    missing cards. A seed of its own still needing such a card is contested: in the
    plan its chance counts for (1 - w), so an uncontested candidate is preferred and
    the contested one discarded from first, and p_win falls by w times the share of
    planned melds still to complete that are contested.
    """

    def __init__(self, *args, w=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.w = w
        self.collected = 0          # plans with a contested meld (for the report)

    def _upstream_keeps(self, view):
        facts = self._view_facts(view)
        if 'upstream' not in facts:
            up = (view.player_idx - 1) % view.num_players
            ranks, cards = set(), set()
            if not view.players[up].is_down:
                req_sets, req_runs = view.objective
                hand = self._game.players[up].private_hand
                if req_sets:
                    ranks = {r for r in range(13) if hand[:, r].sum() >= 2}
                if req_runs:
                    for suit in range(4):
                        for start in range(11):
                            window = range(start, start + 4)
                            if sum(hand[suit, p] > 0 for p in window) >= 2:
                                cards |= {(suit, p % 13) for p in window}
            facts['upstream'] = (frozenset(ranks), frozenset(cards))
        return facts['upstream']

    def _contested(self, seed, keeps):
        ranks, cards = keeps
        if seed['distance'] == 0:
            return False
        if seed['type'] == 'set':
            return seed['target_rank'] in ranks
        return any((seed['suit'], p % 13) in cards for p in seed['missing_ranks'])

    def _allocate_seeds(self, hand_tensor, req_sets, req_runs, view, extra_turns=0):
        """As ProbabilisticAgent._allocate_seeds, with contested seeds discounted."""
        keeps = self._upstream_keeps(view)
        seeds = self._parse_all_valid_seeds(hand_tensor, req_sets, req_runs)
        wanted = np.zeros((4, 13))
        for seed in seeds:
            if seed['type'] == 'set':
                wanted[:, seed['target_rank']] = 1
            else:
                for pos in seed['missing_ranks']:
                    wanted[seed['suit'], pos % 13] = 1
        take = self._take_mask(view)
        model = Availability(view, self._view_facts(view)['belief'], hand_tensor, wanted,
                             extra_turns=extra_turns,
                             take=None if take is None else take * wanted)
        averages_seen = {}

        def average(seed):
            if seed['type'] == 'set':
                key = ('set', seed['target_rank'], seed['distance'])
            else:
                key = ('run', seed['suit'], tuple(seed['missing_ranks']))
            if key not in averages_seen:
                if seed['type'] == 'set':
                    curve = model.set_chance(seed['target_rank'], seed['distance'])
                else:
                    curve = model.run_chance(seed['suit'], seed['missing_ranks'])
                averages_seen[key] = float(model.p_turns @ curve)
            a = averages_seen[key]
            return a * (1 - self.w) if self._contested(seed, keeps) else a

        needed_cards = 0
        planned_open = contested = 0
        slotted_mask = np.zeros((4, 14), dtype=np.int8)
        working_hand = hand_tensor.copy()
        sets_found = runs_found = 0
        while sets_found < req_sets or runs_found < req_runs:
            current = self._parse_all_valid_seeds(working_hand, req_sets - sets_found,
                                                  req_runs - runs_found)
            if not current:
                break
            averages = [average(seed) for seed in current]
            seed = current[max(range(len(current)), key=averages.__getitem__)]
            needed_cards += seed['distance']
            if seed['distance'] > 0:
                planned_open += 1
                contested += self._contested(seed, keeps)
            if seed['type'] == 'set':
                sets_found += 1
                rank = seed['target_rank']
                for s in range(4):
                    while working_hand[s, rank] > 0:
                        remove_card(working_hand, s, rank)
                        slotted_mask[s, rank] += 1
            else:
                runs_found += 1
                suit, start = seed['suit'], seed['target_window_start']
                for r in range(start, start + 4):
                    if working_hand[suit, r] > 0:
                        remove_card(working_hand, suit, r)
                        slotted_mask[suit, r] += 1

        curve = model.sets_chance(hand_tensor, req_sets) * model.runs_chance(hand_tensor, req_runs)
        curve = np.where(model.card_budget >= needed_cards, curve, 0.0)
        p_win = float(model.p_turns @ curve)
        if contested:
            p_win *= 1 - self.w * contested / planned_open
        return p_win, slotted_mask

    def _decide(self, state_id, view, legal):
        action = super()._decide(state_id, view, legal)
        if state_id == 'discard_phase' and not view.me.is_down and any(self._upstream_keeps(view)):
            self.collected += 1         # discards made while the upstream player is collecting
        return action


KINDS = {
    'open': lambda: OpenHandAgent(random_seed=101),
    'complete': lambda: CollectorAgent(random_seed=101, reach='complete'),
    'partial': lambda: CollectorAgent(random_seed=101, reach='partial'),
    'partial_stock': lambda: CollectorAgent(random_seed=101, reach='partial', stock_bar=0.25),
    # Stage B: before the objective only (no collecting after it)
    'b0': lambda: CollectorAgent(random_seed=101, reach='partial', collect=False, before_tol=1e-9),
    'b1': lambda: CollectorAgent(random_seed=101, reach='partial', collect=False, before_tol=1.0),
    'b3': lambda: CollectorAgent(random_seed=101, reach='partial', collect=False, before_tol=3.0),
    # Stage C: seeding once it holds its objective (no collecting, nothing before it)
    'c3': lambda: CollectorAgent(random_seed=101, collect=False, seed_tol=3.0),
    'c_any': lambda: CollectorAgent(random_seed=101, collect=False, seed_tol=float('inf')),
    # Stage D: plan the objective around cards that will go on opponents' melds
    'd_complete': lambda: LayoffPlanAgent(random_seed=101, reach='complete'),
    'd_partial': lambda: LayoffPlanAgent(random_seed=101, reach='partial'),
    'd_partial_half': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.5),
    'd_w25': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.25),
    'd_w50': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.5),
    'd_w75': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.75),
    'd_w10': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.1),
    'd_w25_norerank': lambda: LayoffPlanAgent(random_seed=101, reach='partial', w=0.25, rerank=False),
    # Stage E: steer away from what the upstream player collects (open-hand ceiling)
    'e_w25': lambda: UpstreamContestAgent(random_seed=101, w=0.25),
    'e_w50': lambda: UpstreamContestAgent(random_seed=101, w=0.5),
    # Public information only
    'hard': lambda: ProbabilisticAgent(random_seed=101),
    'hard_pub10': lambda: PublicLayoffAgent(random_seed=101, w=0.1),
    'hard_pub25': lambda: PublicLayoffAgent(random_seed=101, w=0.25),
    'easy': lambda: HeuristicAgent(random_seed=101),
    'easy_pub': lambda: LayoffHeuristicAgent(random_seed=101, source='public'),
    'easy_truth': lambda: LayoffHeuristicAgent(random_seed=101, source='truth'),
    'easy_lib': lambda: HeuristicAgent(random_seed=101, layoff_tiebreak=True),   # the same, as shipped
}


def _play(task):
    """As ablation_effect.play (the workers import this module afresh, so it lives here)."""
    kind, seed = task
    name, _, opponents = kind.partition('@')        # 'hard_pub25@hard': against Hard bots
    other = ProbabilisticAgent if opponents == 'hard' else HeuristicAgent
    agents = [KINDS[name]()] + [other(random_seed=100 * (i + 1)) for i in range(1, 4)]
    ctx = GameContext(num_players=4, seed=seed)
    eng = JoeEngine(ctx)
    eng.advance()
    t0 = time.perf_counter()
    downs = []        # seat 0's go-downs: (round, circuit, cards in hand before going down)
    while (d := eng.decider()) is not None:
        st, i = d
        a = agents[i].select_action(st, PlayerView(ctx, i), ctx.legal_actions(i, st))
        if i == 0 and isinstance(a, GoDown):
            downs.append((ctx.current_round_idx, ctx.current_circuit, len(ctx.players[0].hand_list)))
        eng.apply(a)
    scores = [p.score for p in ctx.players]
    return kind, seed, scores[0] - sum(scores[1:]) / 3, scores[0] <= min(scores), time.perf_counter() - t0, \
        getattr(agents[0], 'collected', 0), downs


def _downs_summary(results):
    """Rounds seat 0 went down in, and the mean circuit and hand size when it did."""
    downs = [d for r in results if len(r) > 4 for d in r[4]]
    if not downs:
        return ''
    n = sum(1 for r in results if len(r) > 4)
    return (f" | down {len(downs) / n:.2f}/7 rounds, circuit {sum(d[1] for d in downs) / len(downs):.2f},"
            f" {sum(d[2] for d in downs) / len(downs):.1f} cards")


if __name__ == '__main__':
    N, FIRST, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    kinds = tuple(sys.argv[4:])
    seeds = list(range(FIRST, FIRST + N))
    try:
        with open(OUT) as f:
            saved = {k: {int(s): v for s, v in d.items()} for k, d in json.load(f).items()}
    except FileNotFoundError:
        saved = {}
    with Pool(15) as p:
        for k in kinds:
            if k in saved and all(s in saved[k] for s in seeds):
                continue
            out = p.map(_play, [(k, s) for s in seeds])
            saved[k] = {s: rest for _, s, *rest in out}
            with open(OUT, 'w') as f:
                json.dump(saved, f)
            for kk in saved:
                base = kinds[0]          # each kind is compared with the first named
                vs = ci([saved[kk][s][0] - saved[base][s][0] for s in seeds]) if base in saved and kk != base else (0, 0)
                rel = ci([saved[kk][s][0] for s in seeds])
                print(f"{kk:14} win {100 * sum(saved[kk][s][1] for s in seeds) / len(seeds):5.1f}%"
                      f" | vs table {rel[0]:6.1f} ± {rel[1]:4.1f} | vs base {vs[0]:6.1f} ± {vs[1]:4.1f}"
                      f" | {sum(saved[kk][s][2] for s in seeds) / len(seeds):.1f}s/game"
                      f" | collected {sum(saved[kk][s][3] for s in seeds) / len(seeds):.1f}/game"
                      + _downs_summary([saved[kk][s] for s in seeds]), flush=True)
