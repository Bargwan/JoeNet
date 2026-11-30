"""
Agents that play Joe. At each decision an agent is given the legal actions
(GameContext.legal_actions(), see actions.py) and returns one of them.

- RandomAgent:        picks any legal action.
- HeuristicAgent:     the rule-based baseline.
- ProbabilisticAgent: chooses by expected value, using draw probabilities.
- BayesianAgent:      designed but not built.
"""
import random

import numpy as np

from actions import (
    CallMayI,
    Destination,
    Discard,
    EndTablePlay,
    GoDown,
    Pass,
    PickDiscard,
    PickStock,
    Place,
    Wait,
)
from availability import (Availability, down_opponent_threat, load_params, open_run_ends,
                          poisson_at_least)
from belief_state import BeliefState
from cards import Card, Rank, Suit
from melds import find_all_melds, find_melds
from player_view import PlayerView
from tensors import add_card, faces, remove_card


def _run_distance(rank_a, rank_b):
    """How far apart two ranks are in a run; an Ace sits next to both the 2 and the King."""
    positions = {0: (0, 13)}
    return min(abs(a - b) for a in positions.get(int(rank_a), (int(rank_a),))
               for b in positions.get(int(rank_b), (int(rank_b),)))


# Meld level of a card that shares no meld with another card in hand (see _meld_level)
_ISOLATED = (-9, 0)


def _public_melds(view, i, req_sets, req_runs):
    """The melds opponent `i` seems to be building, from public information only: the
    cards they are known to hold (picked up from the discard pile, and not since
    discarded or laid). A known card of a rank suggests a set (if sets are needed);
    known cards of a suit suggest a run through them (if runs are needed): two within
    a 4-card window span one, a lone card a run through it. Returns (set ranks, runs),
    runs as (suit, low, high)."""
    known = np.clip(view.player_pickup_counts[i].astype(np.int16) - view.player_discard_counts[i]
                    - view.player_laid_counts[i], 0, None)
    set_ranks, runs = set(), []
    if req_sets:
        set_ranks |= {r for r in range(13) if known[:, r].sum() > 0}
    if req_runs:
        for suit in range(4):
            ranks = sorted({r for r in range(13) if known[suit, r] > 0})
            used = set()
            for a in ranks:
                for b in ranks:
                    if a < b <= a + 3:
                        runs.append((suit, a, b))
                        used |= {a, b}
            runs += [(suit, r, r) for r in ranks if r not in used]
    return set_ranks, runs


def _place_seq(cards, set_ranks, runs):
    """The cards of a (4, 14) tensor that would go on the given melds (set ranks, and
    (suit, low, high) runs in columns 0-13), each run growing as cards are placed, as
    HeuristicAgent._placeable_in_sequence does for the table."""
    placed = np.zeros((4, 14), dtype=np.int8)
    left = {(s, r): c for s, r, c in faces(cards)}
    ends = [list(run) for run in runs]
    progress = True
    while progress:
        progress = False
        for (s, r), count in left.items():
            if count == 0:
                continue
            if r in set_ranks:
                for _ in range(count):
                    add_card(placed, s, r)
                left[(s, r)] = 0
                progress = True
                continue
            for run in ends:
                if run[0] != s or left[(s, r)] == 0:
                    continue
                for pos in ((0, 13) if r == 0 else (r,)):
                    if pos == run[1] - 1:
                        run[1] = pos
                    elif pos == run[2] + 1:
                        run[2] = pos
                    else:
                        continue
                    add_card(placed, s, r)
                    left[(s, r)] -= 1
                    progress = True
                    break
    return placed


class Agent:
    """Base class for agents."""

    def select_action(self, state_id, view, legal):
        """
        Returns the action to take: one of `legal`, the list from
        GameContext.legal_actions for this decision. `view` is the deciding
        player's PlayerView (their own hand plus public information);
        `state_id` names the decision, e.g. 'pickup_decision'.
        """
        raise NotImplementedError


class RandomAgent(Agent):
    """Picks a legal action uniformly at random."""

    def __init__(self, random_seed=None):
        self.rng = random.Random(random_seed)

    def select_action(self, state_id, view, legal):
        """Picks one of the legal actions at random."""
        return self.rng.choice(legal)


class HeuristicAgent(Agent):
    """
    The rule-based baseline, meant to play like a basic human player
    (see heuristic_agent_theory.md).
    ProbabilisticAgent inherits from it and uses its decisions wherever it has
    no expected-value logic of its own (e.g. placing Key Cards on the table).
    """

    def __init__(self, random_seed=None, hold_back=0.0, hold_lull=(6, 12), hold_wait=(1, 3),
                 hold_threat=(2, 3), layoff_tiebreak=False):
        """
        layoff_tiebreak: among the discards it would otherwise pick between (all of
        one penalty), keep a card that would go on a meld an opponent who isn't down
        seems to be building, from the cards they picked up (see _public_melds), and
        throw another: when they go down it can be laid off on theirs. (Measured in
        experiments/awareness: about 2 points a game better.)
        hold_back: the chance, drawn afresh each round, that the agent sits on a
        complete objective rather than going down, hoping to go down and out in one
        turn and catch the table with full hands (see _holding_back). 0: it never does.
        Either one chance for every round, or a sequence with one per round (index 0
        is [3,3]); rounds past its end use 0.
        How long a hold lasts, each a (fewest, most) range of circuits or cards that
        a holding round draws from:
        hold_lull: circuits it waits while no opponent is down.
        hold_wait: circuits it waits once an opponent is down (there is then a table
          to lay its spare cards on).
        hold_threat: it gives up as soon as a down opponent has this many cards or
          fewer.
        """
        self.rng = random.Random(random_seed)
        self._taken_this_turn = None  # the card taken from the discard pile this turn
        self.hold_back = hold_back
        self.hold_lull, self.hold_wait, self.hold_threat = hold_lull, hold_wait, hold_threat
        self._hold = None  # this round's hold-back plan (see _holding_back)
        self.layoff_tiebreak = layoff_tiebreak

    def select_action(self, state_id, view, legal):
        """
        Chooses an action with simple rules for each decision:
        - Pickup: take the discard if it fits the table (when down, or when holding
          the objective) or helps the objective; otherwise draw from the stock.
        - May-I: call if the discard advances the objective, or from Round 4 on,
          if it is useful and the hand has 11 cards or fewer.
        - Go down: go down if that leaves 5 or fewer cards that can't be placed;
          otherwise go down with a probability that rises with time and threat.
        - Table play: place every Key Card, preferring runs (at random) to sets.
        - Discard: a decision tree (see _choose_discard), never the card just
          taken from the discard pile.
        """
        if state_id == 'pickup_decision':
            action = self._choose_pickup(view, legal)
            self._taken_this_turn = view.top_discard if action == PickDiscard() else None
            return action
        return self._choose_other(state_id, view, legal)

    def _choose_pickup(self, view, legal):
        """The pickup decision (see select_action)."""
        player_idx = view.player_idx
        player = view.me
        discard_top = view.top_discard
        if discard_top is None:
            return PickStock()
        can_take_discard = PickDiscard() in legal

        # 1. Holding the objective but not down: take a discard that fits the table
        if can_take_discard and not player.is_down and view.check_hand_objective(player_idx):
            if view.is_key_card(int(discard_top.suit), int(discard_top.rank)):
                return PickDiscard()

        # 2. Standard pickup logic
        if player.is_down:
            if can_take_discard and view.is_key_card(int(discard_top.suit),
                                                     int(discard_top.rank)):
                return PickDiscard()
        elif can_take_discard:
            if self._advances_objective(discard_top, player_idx, view):
                return PickDiscard()
            if self._is_useful_pickup(discard_top, player_idx, view):
                return PickDiscard()

        # 3. Otherwise draw from the stock
        return PickStock()

    def _choose_other(self, state_id, view, legal):
        """Every decision except the pickup (see select_action)."""
        player_idx = view.player_idx
        player = view.me
        hand = player.hand_list
        discard_top = view.top_discard

        # --- Phase: MAY-I DECISION ---
        if state_id == 'may_i_decision' and discard_top:
            # 1. The discard completes another meld towards the objective
            if self._advances_objective(discard_top, player_idx, view):
                return CallMayI()

            # 2. From Round 4 ([3, 3, 3]) on, also call for merely useful cards
            if view.current_round_idx >= 3 and len(hand) <= 11:
                if self._is_useful_pickup(discard_top, player_idx, view):
                    return CallMayI()

            return Pass()

        # --- Phase: GO DOWN DECISION ---
        elif state_id == 'go_down_decision':
            if any(isinstance(a, GoDown) for a in legal) and self._holding_back(view, player_idx):
                return Wait()
            if any(isinstance(a, GoDown) for a in legal):
                # Go down if it leaves 5 or fewer cards that can't be placed
                if self._cards_left_on_going_down(view, player_idx) <= 5:
                    return self._choose_go_down(view, player_idx, legal)

                # Otherwise apply patience pressure
                go_down_prob = self._calculate_go_down_probability(view, player_idx)
                if self.rng.random() <= go_down_prob:
                    return self._choose_go_down(view, player_idx, legal)
            return Wait()

        # --- Phase: TABLE PLAY DECISION ---
        elif state_id == 'table_play_phase':
            # Place every Key Card, one per decision. Prefer runs (chosen at random),
            # which tends to end rounds sooner; otherwise use a set.
            placements = sorted((a for a in legal if isinstance(a, Place)),
                                key=lambda a: (a.destination, a.suit, a.rank))
            run_plays = [a for a in placements if a.destination != Destination.ON_SET]
            set_plays = [a for a in placements if a.destination == Destination.ON_SET]
            if run_plays:
                return self.rng.choice(run_plays)
            if set_plays:
                return set_plays[0]
            return EndTablePlay()

        # --- Phase: DISCARD DECISION ---
        elif state_id == 'discard_phase' and hand:
            return self._choose_discard(view, player_idx)

        # --- FALLBACK ---
        return self.rng.choice(legal)

    def _holding_back(self, view, player_idx):
        """
        Whether to sit on the complete objective this turn instead of going down: a
        bluff, played as a mixed strategy so that it can't be read. Each round the
        agent holds back with chance `hold_back`, and if it does, it also draws how
        long it will wait: hold_lull circuits while nobody else is down, then
        hold_wait more once someone is (their melds are where its spare cards can
        go), giving up early if a down opponent gets to hold_threat cards. It goes
        down the moment it can go out at once (at most one card left, to discard,
        after laying its melds and placing every card that then fits, its own new
        melds included). While it holds, it discards towards that (_objective_discard).
        """
        round_idx = view.current_round_idx
        chance = self._hold_back_chance(round_idx)
        if chance <= 0.0:
            return False
        if self._hold is None or self._hold['round'] != round_idx:
            self._hold = {'round': round_idx,
                          'holding': self.rng.random() < chance,
                          'lull': self.rng.randint(*self.hold_lull),
                          'wait': self.rng.randint(*self.hold_wait),
                          'threat': self.rng.randint(*self.hold_threat),
                          'since': None, 'down_since': None}
        hold = self._hold
        if not hold['holding']:
            return False
        now = view.current_circuit
        if hold['since'] is None:
            hold['since'] = now
        if self._cards_left_on_going_down(view, player_idx) <= 1:
            return False  # down and out in one turn: the moment it was waiting for
        down = [p for i, p in enumerate(view.players) if i != player_idx and p.is_down]
        if down and hold['down_since'] is None:
            hold['down_since'] = now
        if any(p.hand_size <= hold['threat'] for p in down) \
                or (hold['down_since'] is None and now - hold['since'] >= hold['lull']) \
                or (hold['down_since'] is not None and now - hold['down_since'] >= hold['wait']):
            hold['holding'] = False
            return False
        return True

    def _cards_left_on_going_down(self, view, player_idx, without=None):
        """
        The fewest cards left in hand after going down (with any melds meeting the
        objective) and placing every card that then fits, own new melds included;
        `without`: as if that card ((suit, rank)) were not in hand. len(hand) + 1 if
        the objective isn't met.
        """
        hand = view.me.private_hand.copy()
        if without is not None:
            remove_card(hand, *without)
        req_sets, req_runs = view.objective
        best = len(view.me.hand_list) + 1
        for melds in find_all_melds(hand, req_sets, req_runs)[:6]:
            future = view.lookahead()
            if without is not None:
                future.players[player_idx].remove_card(*without)
            future.go_down(player_idx, list(melds))
            future._place_key_cards(player_idx)
            best = min(best, future.players[player_idx].hand_size)
        return best

    def _objective_discard(self, view, player_idx):
        """
        Holding the objective but not down: the card whose discard leaves the fewest
        cards after going down (_cards_left_on_going_down), so the hand works towards
        going out at once (keeping a card that will go on its own new meld); the
        highest penalty among those, then at random. Never the card just
        taken from the discard pile (unless another copy is held).
        """
        hand = view.me.hand_list
        taken = self._taken_this_turn
        scored = {}
        for card in hand:
            key = (int(card.suit), int(card.rank))
            if key in scored or (card is taken and sum(
                    (int(c.suit), int(c.rank)) == key for c in hand) == 1):
                continue
            scored[key] = (self._cards_left_on_going_down(view, player_idx, key),
                           -view.config.card_penalty(card.rank))
        if not scored:
            return None
        best = min(scored.values())
        suit, rank = self.rng.choice(sorted(k for k, v in scored.items() if v == best))
        return Discard(suit, rank)

    def _hold_back_chance(self, round_idx):
        """This round's chance of holding back (hold_back is one chance, or one per round)."""
        if isinstance(self.hold_back, (int, float)):
            return float(self.hold_back)
        return float(self.hold_back[round_idx]) if round_idx < len(self.hold_back) else 0.0

    def _choose_go_down(self, view, player_idx, legal):
        """
        The GoDown (of those in `legal`) that leaves the lowest penalty value in
        hand once every placeable card has been placed. Ties are broken at random.
        """
        options = [a for a in legal if isinstance(a, GoDown)]
        if len(options) == 1:
            return options[0]

        scored = []
        for option in options:
            future = view.lookahead()
            future.go_down(player_idx, list(option.melds))
            future._place_key_cards(player_idx)
            scored.append((future.hand_penalty(player_idx), option))

        lowest = min(score for score, _ in scored)
        return self.rng.choice([option for score, option in scored if score == lowest])

    # ==========================================
    # DECISION HELPERS
    # ==========================================

    def _is_useful_pickup(self, target_card, player_idx, view):
        """
        True if the card is near a meld the hand still needs: same rank as a held
        card (sets), or same suit within 2 ranks of a held card (runs). A duplicate
        of a held card is refused when only runs are still needed, and so is a card
        the discard tree would not keep (it is among the cards it would choose
        the discard from).
        """
        hand = view.me.hand_list
        req_sets, req_runs = view.objective
        needs_sets, needs_runs = self._still_needed(view)

        if needs_runs and not needs_sets:
            for card in hand:
                if card.suit == target_card.suit and card.rank == target_card.rank:
                    return False  # Refuse duplicate from discard for runs

        run_neighbour_found = False
        set_neighbour_found = False

        for card in hand:
            if needs_runs and card.suit == target_card.suit:
                if 0 < _run_distance(card.rank, target_card.rank) <= 2:
                    run_neighbour_found = True
            if needs_sets and card.rank == target_card.rank:
                set_neighbour_found = True

        if needs_runs and needs_sets:
            near = run_neighbour_found if req_runs >= req_sets else (run_neighbour_found
                                                                     or set_neighbour_found)
        elif needs_runs:
            near = run_neighbour_found
        elif needs_sets:
            near = set_neighbour_found
        else:
            near = False
        if not near:
            return False

        with_card = view.me.private_hand.copy()
        add_card(with_card, int(target_card.suit), int(target_card.rank))
        options = self._discard_options(view, hand + [target_card], with_card)
        return not any(c is target_card for c in options)

    def _choose_discard(self, view, player_idx):
        """
        The discard, by a decision tree (heuristic_agent_theory.md, Section 2):
        1. Not down: keep cards whose removal would break a completed meld of the
           objective.
        2. Holding the objective but not down: _objective_discard. Down: keep Key
           Cards; discard the rest.
        3. Still building: discard a duplicate first when only runs are still
           needed; otherwise a card at the lowest meld level (_meld_level).
        Among the cards left, the highest-penalty one goes; if several share that
        penalty, one is picked at random. The card taken from the discard pile this
        turn is never discarded (unless it is the only card).
        """
        if not view.me.is_down and view.check_hand_objective(player_idx) \
                and (best := self._objective_discard(view, player_idx)):
            return best
        discard = self.rng.choice(self._discard_options(
            view, view.me.hand_list, view.me.private_hand, exclude=self._taken_this_turn))
        return Discard(discard.suit, discard.rank)

    def _discard_options(self, view, hand, held, exclude=None):
        """
        The cards _choose_discard would pick between for this hand (`hand` is the
        list of cards, `held` its tensor; they may differ from the real hand when
        testing a pickup). `exclude` is never among them unless it is the only card.
        """
        is_down = view.me.is_down
        req_sets, req_runs = view.objective
        progress = 0 if is_down else self._get_objective_progress(held, req_sets, req_runs, view)
        building = not (is_down or find_melds(held, req_sets, req_runs) is not None)
        needs_sets, needs_runs = self._still_needed(view, held)
        live = self._live_cards(view, held)

        def keep_priority(card):
            """Higher keeps the card; the lowest is discarded."""
            if building:
                is_key = False
                duplicate = (needs_runs and not needs_sets
                             and sum(c.suit == card.suit and c.rank == card.rank
                                     for c in hand) > 1)
                level = _ISOLATED if duplicate else self._meld_level(
                    card, needs_sets, needs_runs, held, live)
            else:
                is_key = view.is_key_card(int(card.suit), int(card.rank))
                duplicate, level = False, _ISOLATED
            protected = self._breaks_objective(card, held, progress, view)
            return (protected, is_key, not duplicate, level,
                    -view.config.card_penalty(card.rank))

        scored = [(card, keep_priority(card)) for card in hand if card is not exclude]
        if not scored:
            return list(hand)
        lowest = min(p for _, p in scored)
        options = [card for card, p in scored if p == lowest]
        return self._keep_layoffs(view, options) if self.layoff_tiebreak else options

    def _keep_layoffs(self, view, options):
        """The layoff tie-break (see __init__): `options` without the cards that would
        go on opponents' coming melds, unless that leaves none."""
        req_sets, req_runs = view.objective
        set_ranks, runs = set(), []
        for i, p in enumerate(view.players):
            if i != view.player_idx and not p.is_down:
                ranks, rs = _public_melds(view, i, req_sets, req_runs)
                set_ranks |= ranks
                runs += rs
        if not set_ranks and not runs:
            return options
        tensor = np.zeros((4, 14), dtype=np.int8)
        for c in options:
            add_card(tensor, int(c.suit), int(c.rank))
        fits = _place_seq(tensor, set_ranks, runs)
        rest = [c for c in options if fits[int(c.suit), int(c.rank) % 13] == 0]
        return rest or options

    def _still_needed(self, view, hand=None):
        """
        (needs sets, needs runs): whether the hand (a tensor; the real hand by
        default) still lacks the objective's sets / runs.
        """
        hand = view.me.private_hand if hand is None else hand
        req_sets, req_runs = view.objective
        needs_sets = req_sets > 0 and find_melds(hand, req_sets, 0) is None
        needs_runs = req_runs > 0 and find_melds(hand, 0, req_runs) is None
        return needs_sets, needs_runs

    @staticmethod
    def _live_cards(view, held):
        """
        Copies (0-2) of each card that could still reach this hand, as far as a
        player can see without remembering anything: two of every card, minus the
        table melds and the hand (`held`). Buried discards are not remembered, so
        they still count as live.
        """
        seen = view.table_sets.astype(np.int16) + view.table_runs + held
        return np.clip(2 - seen, 0, 2)

    @staticmethod
    def _meld_level(card, needs_sets, needs_runs, held, live):
        """
        How close the card is to its nearest meld that can still be finished
        (every missing card live, see _live_cards), as (-cards still needed,
        1 for a run / 0 for a set): higher is kept, and a run beats a set needing
        as many cards. Only melds shared with another card in hand count: a set
        from a pair or more of this rank (if sets are needed), or a 4-card run
        holding at least two of its cards (if runs are needed). _ISOLATED if none.
        From lowest to highest: isolated, run needing 2, set needing 1, run needing 1.
        """
        best = _ISOLATED
        suit, rank = int(card.suit), int(card.rank)
        if needs_sets:
            have = int(held[:, rank].sum())
            if have >= 2 and (have >= 3 or int(live[:, rank].sum()) >= 3 - have):
                best = max(best, (-max(0, 3 - have), 0))
        if needs_runs:
            spots = {0, 13} if rank == 0 else {rank}
            for start in range(11):
                window = range(start, start + 4)
                if not spots & set(window):
                    continue
                if not all(held[suit, p] > 0 or live[suit, p] > 0 for p in window):
                    continue
                distinct = sum(held[suit, p] > 0 for p in window)
                if distinct >= 2:
                    best = max(best, (-(4 - distinct), 1))
        return best

    def _calculate_go_down_probability(self, view, player_idx):
        """
        Chance of going down now: at least 0.5, rising with circuits played
        (relative to 8 + round index) and with how few cards a down opponent holds.
        """
        prob = 0.5
        patience_threshold = 8.0 + view.current_round_idx
        turn_pressure = view.current_circuit / patience_threshold
        prob = max(prob, turn_pressure)

        for i, p in enumerate(view.players):
            if i != player_idx and p.is_down:
                cards_left = p.hand_size
                prob = max(prob, 1.0 - (cards_left * 0.1))

        return min(1.0, prob)

    def _advances_objective(self, discard_card, player_idx, view):
        """
        True if adding this card lets the hand complete more of the objective's
        melds than before. False if the objective is already met.
        """
        player = view.me
        req_sets, req_runs = view.config.objective_map[view.current_round_idx]

        if find_melds(player.private_hand, req_sets, req_runs) is not None:
            return False

        base_progress = self._get_objective_progress(player.private_hand, req_sets, req_runs, view)
        temp_tensor = player.private_hand.copy()
        suit, rank = discard_card.suit.value, discard_card.rank.value
        add_card(temp_tensor, suit, rank)

        new_progress = self._get_objective_progress(temp_tensor, req_sets, req_runs, view)
        return new_progress > base_progress

    def _breaks_objective(self, candidate_card, held, base_progress, view):
        """
        True if removing this card from the hand (tensor `held`) lowers the
        objective progress below `base_progress`.
        """
        if base_progress == 0:
            return False
        req_sets, req_runs = view.objective

        temp_tensor = held.copy()
        suit, rank = candidate_card.suit.value, candidate_card.rank.value
        remove_card(temp_tensor, suit, rank)

        new_progress = self._get_objective_progress(temp_tensor, req_sets, req_runs, view)
        return new_progress < base_progress

    def _get_objective_progress(self, tensor, req_sets, req_runs, view):
        """The largest number of the objective's melds this hand can complete."""
        for total in range(req_sets + req_runs, 0, -1):
            for s in range(min(total, req_sets), -1, -1):
                r = total - s
                if r <= req_runs:
                    if find_melds(tensor, s, r) is not None:
                        return total
        return 0


class ProbabilisticAgent(HeuristicAgent):
    """
    Chooses pickups, May-Is, going down and discards by expected value (EV) in
    penalty points. Each option is scored by evaluating the hand it would leave:
    the chance of completing the objective from draw probabilities over the
    remaining turns, weighed against the chance an opponent ends the round first.
    Table play is left to HeuristicAgent. See probabilistic_agent_theory.md.

    With objective_first=True it instead chases the objective single-mindedly
    until it holds it: pickups, May-Is and discards maximise the chance of
    completing the objective, ignoring points and opponents. Once it holds the
    objective (or is down) it uses the expected-value logic as normal.
    """

    def __init__(self, random_seed=None, risk_weight=1.0, objective_first=False,
                 pickup_ratio=1.1, may_i_ratio=1.5, undown_threat=0.065, survival_weight=1.0,
                 hold_back=0.0, last_up_wait=3, **hold):
        """
        p_win (the chance of completing the objective) comes from the availability
        model (availability.py): every route a card can arrive by, how long the
        round is likely to last, and every meld the cards could make.
        risk_weight scales the agent's own penalty risk in the expected-value
        formula (higher = more cautious).
        undown_threat: per-turn chance that an opponent who isn't down goes down and
        out in one turn.
        survival_weight: how many of the turns needed to discard the deadwood the
        agent must survive to go out (1 = every turn; 0 = completing the objective
        counts as going out, so deadwood is never at risk once it is complete).
        objective_first: chase the objective before weighing points (see above).
        pickup_ratio / may_i_ratio (objective_first only): take the discard, or call
        a May-I, when it multiplies the chance of completing the objective by more
        than this.
        hold_back (and hold_lull / hold_wait / hold_threat in `hold`): holding back
        from going down, as for HeuristicAgent. (Its own discard, by expected value,
        is kept while it holds.)
        last_up_wait: once every opponent is down, the most circuits it waits before
        going down (see _last_one_up).
        """
        super().__init__(random_seed, hold_back, **hold)
        self.risk_weight = risk_weight
        self.objective_first = objective_first
        self.pickup_ratio = pickup_ratio
        self.may_i_ratio = may_i_ratio
        self.undown_threat = undown_threat
        self._facts = None  # see _view_facts
        self.survival_weight = survival_weight
        self.last_up_wait = last_up_wait
        self._all_down = None  # (round, circuit) when every opponent was first seen down

    def _last_one_up(self, view, player_idx):
        """
        Whether it has waited long enough as the only player not down. Waiting keeps
        the table locked, and when the opponents' only remaining plays are on melds
        it holds (or nothing can go on the table at all), the expected value says
        wait on every turn, so the round would run on to the engine's cap: no person
        sits on a complete objective like that. Once every opponent is down, it waits
        at most last_up_wait more circuits.
        """
        if not all(p.is_down for i, p in enumerate(view.players) if i != player_idx):
            return False
        now = (view.current_round_idx, view.current_circuit)
        if self._all_down is None or self._all_down[0] != now[0]:
            self._all_down = now
        return now[1] - self._all_down[1] >= self.last_up_wait

    # ==========================================
    # OBJECTIVE-FIRST MODE
    # ==========================================

    def _objective_chance(self, hand_tensor, view, player_idx):
        """Chance of completing the round objective from this hand (p_win)."""
        req_sets, req_runs = view.config.objective_map[view.current_round_idx]
        p_win, _ = self._find_best_seed_allocation(hand_tensor, req_sets, req_runs, view,
                                                   player_idx)
        return p_win

    def _best_discard_for_objective(self, hand_tensor, view, player_idx, exclude=None):
        """
        (chance, card) for the discard that keeps the best chance of completing
        the objective; among equal chances, the highest-value card. `exclude`
        (suit, rank) is not discarded unless it is the only card.
        """
        best = None
        for suit in range(4):
            for rank in range(13):
                if hand_tensor[suit, rank] == 0 or not self._may_discard(hand_tensor, suit,
                                                                         rank, exclude):
                    continue
                remaining = hand_tensor.copy()
                remove_card(remaining, suit, rank)
                card = Card(Suit(suit), Rank(rank))
                key = (self._objective_chance(remaining, view, player_idx),
                       view.config.card_penalty(card.rank))
                if best is None or key > best[0]:
                    best = (key, card)
        return best[0][0], best[1]

    def _chase_objective(self, state_id, view, player_idx, legal):
        """Pickup, May-I and discard decisions while the objective isn't held yet."""
        hand_tensor = view.me.private_hand

        if state_id == 'discard_phase':
            _, card = self._best_discard_for_objective(hand_tensor, view, player_idx,
                                                       exclude=self._taken_this_turn)
            return Discard(card.suit, card.rank)

        discard_top = view.top_discard
        with_discard = hand_tensor.copy()
        add_card(with_discard, int(discard_top.suit), int(discard_top.rank))
        baseline = self._objective_chance(hand_tensor, view, player_idx)

        if state_id == 'pickup_decision':
            if PickDiscard() in legal:
                after, _ = self._best_discard_for_objective(with_discard, view, player_idx)
                if after > baseline * self.pickup_ratio:
                    return PickDiscard()
            return PickStock()

        # May-I: the discard (and a penalty card) join the hand with no discard
        if self._objective_chance(with_discard, view, player_idx) > baseline * self.may_i_ratio:
            return CallMayI()
        return Pass()

    def _get_penalty_weights(self, view):
        """
        Generates a cached (4, 14) tensor where each index holds the normalized
        penalty value of that specific card (e.g., 0.20 for Aces, 0.05 for Twos).

        Rationale: Matrix multiplication is significantly faster than looping.
        By dividing by 100 here, the engine can calculate the point value of
        an entire 14-card hand in a single C-optimized NumPy operation.
        """
        if not hasattr(self, '_cached_penalty_weights'):
            weights = np.zeros((4, 14), dtype=np.float32)
            # Divide by 100 here to save operations during the evaluation loop.
            # Column 13 (the high Ace) stays 0 so each Ace is counted once.
            for rank in range(13):
                weights[:, rank] = view.config.card_penalty(rank) / 100.0
            self._cached_penalty_weights = weights

        return self._cached_penalty_weights

    def _get_expected_stock_value(self, view, hand_tensor, player_idx):
        """
        Average penalty value of a card a stock draw could be (counting only: any
        card not yet seen), used as the value of a blind stock card.
        """
        available = self._get_drawable_tensor(view, hand_tensor)
        weights = self._get_penalty_weights(view)

        total_unknown_cards = np.sum(available[:, :13])
        if total_unknown_cards == 0:
            return 8.46  # Fallback to the average over a full deck

        # Weights are divided by 100, so multiply back to get points
        return (np.sum(available * weights) / total_unknown_cards) * 100.0

    def _discard_beats_stock(self, view, hand_tensor, player_idx, discard_top):
        """
        True if taking the top discard has a higher EV than the expected EV of
        drawing from the stock, each followed by the best discard, so the two real
        options are compared on equal terms. The stock average is weighted by each
        unseen card's copies (the top discard excluded). To keep it fast:
        - taking the discard is worked out exactly as the turn will play it (every
          discard tried, and going down in the best way if possible), but for a
          stock card only discarding that card or one of the current hand's 3 best
          discards is tried;
        - cards that can't matter (not a Key Card and, while not down, sharing no
          rank with a held card and not within 3 ranks of one in its suit) are
          grouped by penalty value and evaluated once per group;
        - if the hand with the card holds the objective (and the agent isn't down),
          going down this turn in the best way is also tried (_best_go_down), and
          the card is worth the better of staying up and going down;
        - it stops as soon as the stock is sure to win. A drawn card can always be
          discarded again, so no stock card is worth less than the current hand:
          if the discard is no better than the current hand the stock wins at once,
          and otherwise cards not yet evaluated count at the current hand's value.
        """
        def evaluate(tensor):
            return self._evaluate_hand_state(tensor, view, player_idx)

        keep_all = evaluate(hand_tensor)  # the drawn card is discarded again
        drops = []
        for s, r, _ in faces(hand_tensor):
            without = hand_tensor.copy()
            remove_card(without, s, r)
            drops.append((evaluate(without), s, r))
        best_drops = sorted(drops, reverse=True)[:3]

        req_sets, req_runs = view.objective
        can_go_down = not view.me.is_down

        def best_after(suit, rank):
            """A stock card's EV: kept (with one of the best discards) or discarded."""
            best = keep_all
            for _, ds, dr in best_drops:
                tensor = hand_tensor.copy()
                add_card(tensor, suit, rank)
                remove_card(tensor, ds, dr)
                best = max(best, evaluate(tensor))
            if can_go_down:
                with_card = hand_tensor.copy()
                add_card(with_card, suit, rank)
                if find_melds(with_card, req_sets, req_runs) is not None:
                    best = max(best, self._down_this_turn_ev(view, player_idx, suit, rank))
            return best

        # Taking the discard is worked out exactly as the rest of the turn will
        # play it: on a copy of the game after the pickup, the better of waiting
        # (with the best of every discard) and going down in the best way.
        top_suit, top_rank = int(discard_top.suit), int(discard_top.rank)
        future = view.lookahead()
        future.execute_pickup_discard()
        taken = future.players[player_idx].private_hand
        take_ev = self._best_discard_ev(taken, PlayerView(future, player_idx), player_idx)
        if can_go_down and find_melds(taken, req_sets, req_runs) is not None:
            down_ev, _ = self._best_go_down(future, player_idx)
            take_ev = max(take_ev, down_ev)
        if take_ev <= keep_all:
            return False

        unseen = self._get_drawable_tensor(view, hand_tensor)[:, :13].astype(float)
        unseen[top_suit, top_rank] = max(0.0, unseen[top_suit, top_rank] - 1)
        total = unseen.sum()
        if total == 0:
            return take_ev > keep_all

        # The stock's cards: each that matters, then one per group of those that don't
        is_down = view.me.is_down
        held = [(s, r) for s, r, _ in faces(hand_tensor) if r < 13]
        candidates = []  # [copies, (suit, rank)]
        groups = {}  # penalty value -> [copies, a representative card]
        for s in range(4):
            for r in range(13):
                copies = unseen[s, r]
                if copies == 0:
                    continue
                matters = self._is_key(view, s, r) or (not is_down and any(
                    hr == r or (hs == s and _run_distance(hr, r) <= 3) for hs, hr in held))
                if matters:
                    candidates.append([copies, (s, r)])
                else:
                    groups.setdefault(view.config.card_penalty(r), [0.0, (s, r)])[0] += copies
        candidates += groups.values()

        # Evaluate the heaviest first, stopping once the stock is sure to win
        values = {}
        remaining = total
        evaluated = 0.0
        for i in sorted(range(len(candidates)), key=lambda i: -candidates[i][0]):
            copies, card = candidates[i]
            values[i] = best_after(*card)
            evaluated += copies * values[i]
            remaining -= copies
            if (evaluated + remaining * keep_all) / total >= take_ev:
                return False
        # Summed in a fixed order, so the result never depends on the evaluation order
        stock_ev = 0.0
        for i, (copies, _) in enumerate(candidates):
            stock_ev += copies * values[i]
        return take_ev > stock_ev / total

    def _best_discard_ev(self, hand_tensor, view, player_idx):
        """
        EV of the hand after its best discard (every card tried). An empty hand
        has nothing to discard, so it is evaluated as it is (the agent is out).
        """
        best = -float('inf')
        for s, r, _ in faces(hand_tensor):
            remaining = hand_tensor.copy()
            remove_card(remaining, s, r)
            best = max(best, self._evaluate_hand_state(remaining, view, player_idx))
        if best == -float('inf'):
            return self._evaluate_hand_state(hand_tensor, view, player_idx)
        return best

    def _best_go_down(self, future, player_idx, options=None):
        """
        The best way to go down now, as (EV, GoDown), or (None, None) if the player
        can't. `future` is a look-ahead copy of the game with the player's hand
        before this turn's discard. Each way of going down (`options`, or every
        legal one) is followed by placing every Key Card and then the best discard,
        and the one with the highest EV is kept (the first, on a tie). Used by the
        pickup, the go-down-or-wait decision and the choice of melds, so they agree.
        """
        if options is None:
            options = [a for a in future.legal_actions(player_idx, 'go_down_decision')
                       if isinstance(a, GoDown)]
        best_ev, best_option = None, None
        for option in options:
            trial = future.clone()
            trial.go_down(player_idx, list(option.melds))
            trial._place_key_cards(player_idx)
            ev = self._best_discard_ev(trial.players[player_idx].private_hand,
                                       PlayerView(trial, player_idx), player_idx)
            if best_ev is None or ev > best_ev:
                best_ev, best_option = ev, option
        return best_ev, best_option

    def _down_this_turn_ev(self, view, player_idx, suit, rank):
        """
        EV of drawing this card from the stock and going down at once in the best
        way (_best_go_down), worked out on a look-ahead copy.
        """
        future = view.lookahead()
        card = self._take_hidden_card(future, player_idx, suit, rank)
        future.players[player_idx].receive_cards([card])
        ev, _ = self._best_go_down(future, player_idx)
        return -float('inf') if ev is None else ev

    @staticmethod
    def _take_hidden_card(future, player_idx, suit, rank):
        """
        Removes a copy of this card from the cards the player can't see in a
        look-ahead copy and returns it, so the copy keeps every card exactly once:
        from the stock if there, otherwise from an opponent's hand (who gets the
        top stock card instead, keeping their hand size).
        """
        for i, card in enumerate(future.deck):
            if int(card.suit) == suit and int(card.rank) == rank:
                return future.deck.pop(i)
        for i, other in enumerate(future.players):
            if i != player_idx and any(int(c.suit) == suit and int(c.rank) == rank
                                       for c in other.hand_list):
                card = other.remove_card(suit, rank)
                if future.deck:
                    other.receive_cards([future.deck.pop()])
                return card
        return Card(Suit(suit), Rank(rank))

    # ==========================================
    # HAND EVALUATION
    # ==========================================

    def _evaluate_hand_state(self, hand_tensor, view, player_idx, extra_turns=0):
        """Expected value of a hand in penalty points (see _outlook)."""
        return self._outlook(hand_tensor, view, player_idx, extra_turns)['ev']

    def _outlook(self, hand_tensor, view, player_idx, extra_turns=0):
        """
        The expected value (EV) of a hand in penalty points, with its ingredients:
          p_win  - chance of completing the objective (1 once down)
          p_lose - chance an opponent goes out on their next turn
          p_out  - chance of going out: completing the objective, then surviving one
                   more turn for every card still to be discarded (scaled by
                   survival_weight)
        Risk: what we hold if someone else goes out, now or later.
        Reward: the opponents' expected penalties, collected when we go out.
        Each opponent is a separate pairwise comparison, so our risk counts once
        per opponent; risk_weight makes the agent more (> 1) or less (< 1) cautious.
        """
        is_down = view.me.is_down
        if is_down:
            p_win = 1.0
            slotted_mask = np.zeros((4, 14), dtype=np.int8)
        else:
            req_sets, req_runs = view.objective
            p_win, slotted_mask = self._find_best_seed_allocation(
                hand_tensor, req_sets, req_runs, view, player_idx, extra_turns=extra_turns)
            ace_max = np.maximum(slotted_mask[:, 0], slotted_mask[:, 13])
            slotted_mask[:, 0] = ace_max
            slotted_mask[:, 13] = ace_max

        weights = self._get_penalty_weights(view)
        total_hand_points = np.sum(hand_tensor * weights) * 100.0

        # Deadwood: cards outside the planned melds that can't be placed on the table,
        # even in sequence (placing the 9 on a run that ends at 8 lets the 10 follow)
        deadwood = np.clip(hand_tensor - slotted_mask, 0, None)
        deadwood = deadwood - self._placeable_in_sequence(view, deadwood)
        deadwood_points = np.sum(deadwood * weights) * 100.0
        deadwood_cards = int(deadwood[:, :13].sum())

        available = self._get_available_tensor(view, hand_tensor, player_idx)
        unknown = float(np.sum(available[:, :13]))
        avg_unknown_card_val = np.sum(available * weights) * 100.0 / max(1.0, unknown)

        drawable = self._get_drawable_tensor(view, hand_tensor)
        p_lose = self._calculate_avalanche_threat(view, player_idx, drawable,
                                                  float(np.sum(drawable[:, :13])))
        # Deadwood that others' run extensions are likely to unlock needs no discard
        turns_to_shed = deadwood_cards - self._deadwood_unlocked(view, deadwood, deadwood_cards)
        p_out = p_win * (1.0 - p_lose) ** (self.survival_weight * turns_to_shed)

        # Opponents' expected penalties: cards known to be held, plus unknown cards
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
        current_penalty = deadwood_points if is_down else total_hand_points
        future_penalty = (p_win - p_out) * deadwood_points + (1.0 - p_win) * total_hand_points
        risk = self.risk_weight * num_opponents * (
            p_lose * current_penalty + (1.0 - p_lose) * future_penalty)
        reward = (1.0 - p_lose) * p_out * opponents_expected_penalty

        return {'ev': reward - risk, 'p_win': p_win, 'p_lose': p_lose, 'p_out': p_out}

    def _parse_all_valid_seeds(self, hand_tensor, req_sets, req_runs):
        """
        Every partial meld (seed) in the hand that could grow into one the
        objective needs: each rank held (sets) and each 4-card window of a suit
        with at least one card held (runs), with how many cards each still needs.
        """
        seeds = []
        rows = hand_tensor.tolist()  # plain lists: much faster than NumPy for 4-card windows

        if req_sets > 0:
            for rank in range(13):
                held_count = sum(row[rank] for row in rows)
                if held_count > 0:
                    seeds.append({'type': 'set', 'distance': max(0, 3 - held_count),
                                  'target_rank': rank, 'held_count': held_count})

        if req_runs > 0:
            for suit in range(4):
                row = rows[suit]
                # 11 windows of 4 positions: 0-3, 1-4, ... 10-13
                for start_idx in range(11):
                    missing = [pos for pos in range(start_idx, start_idx + 4) if row[pos] == 0]
                    held_unique_ranks = 4 - len(missing)  # duplicates count once
                    if held_unique_ranks > 0:
                        seeds.append({'type': 'run', 'distance': 4 - held_unique_ranks,
                                      'suit': suit, 'target_window_start': start_idx,
                                      'missing_ranks': missing,
                                      'held_unique_ranks': held_unique_ranks})

        return seeds

    def _get_available_tensor(self, view, hand_tensor, player_idx):
        """
        Copies (0-2) of each card the agent could still get with this hand: the
        unseen cards plus the top discard (see BeliefState.available).
        """
        return self._view_facts(view)['belief'].available(hand_tensor)

    def _get_drawable_tensor(self, view, hand_tensor):
        """Copies (0-2) of each card a stock draw could be (see BeliefState.drawable)."""
        return self._view_facts(view)['belief'].drawable(hand_tensor)

    def _view_facts(self, view):
        """
        Facts that depend only on the view, not on the hand being evaluated: the
        belief tensor (where every card is believed to be) and which cards are Key
        Cards. Worked out once per view and reused, since nothing changes while one
        decision is made (select_action clears it).
        """
        if self._facts is None:
            self._facts = {}
        facts = self._facts.get(id(view))
        if facts is None:  # the entry keeps the view alive, so its id can't be reused
            facts = {'view': view, 'belief': self._make_belief(view),
                     'key': [[view.is_key_card(s, r) for r in range(14)] for s in range(4)]}
            self._facts[id(view)] = facts
        return facts

    def _make_belief(self, view):
        """The belief about where every card is: counting only (OpenHandAgent overrides it)."""
        return BeliefState(view)

    def _placeable_in_sequence(self, view, cards):
        """
        Which of `cards` (a 4 x 14 tensor) could be placed on the table melds one
        after another: any number of a rank that has a set on the table, and run
        extensions, where each card placed can open the run's end for the next.
        Returns the placed cards as a 4 x 14 tensor.
        """
        table = self._view_facts(view)
        if 'table_melds' not in table:
            table['table_melds'] = (
                frozenset(int(m.rank) % 13 for m in view.sets_on_table),
                tuple((int(m.suit), int(m.low), int(m.high)) for m in view.runs_on_table))
        set_ranks, runs = table['table_melds']
        placed = np.zeros((4, 14), dtype=cards.dtype)
        left = {(s, r): c for s, r, c in faces(cards)}
        ends = [list(run) for run in runs]   # [suit, low, high], extended as cards go on
        progress = True
        while progress:
            progress = False
            for (s, r), count in left.items():
                if count == 0:
                    continue
                if r in set_ranks:
                    for _ in range(count):
                        add_card(placed, s, r)
                    left[(s, r)] = 0
                    progress = True
                    continue
                for run in ends:
                    if run[0] != s or left[(s, r)] == 0:
                        continue
                    for pos in ((0, 13) if r == 0 else (r,)):
                        if pos == run[1] - 1:
                            run[1] = pos
                        elif pos == run[2] + 1:
                            run[2] = pos
                        else:
                            continue
                        add_card(placed, s, r)
                        left[(s, r)] -= 1
                        progress = True
                        break
        return placed

    def _is_key(self, view, suit, rank):
        """view.is_key_card, remembered for this view."""
        return self._view_facts(view)['key'][suit][rank]

    def _find_best_seed_allocation(self, hand_tensor, req_sets,
                                   req_runs, view, player_idx, extra_turns=0):
        """
        (p_win, mask of the cards the planned melds use), see _allocate_seeds.
        extra_turns adds turns before the round can end (a May-I's blind stock card
        counts as one). Results are remembered for this view, as the same hand is
        often evaluated again.
        """
        cache = self._view_facts(view).setdefault('allocations', {})
        key = (hand_tensor.tobytes(), req_sets, req_runs, extra_turns)
        if key not in cache:
            cache[key] = self._allocate_seeds(hand_tensor, req_sets, req_runs, view,
                                              extra_turns)
        p_win, slotted_mask = cache[key]
        return p_win, slotted_mask.copy()

    def _take_mask(self, view):
        """
        The cards the player would take from the upstream player on a later turn,
        rather than draw from the stock: those that raise p_win more than a stock
        draw would, judged for the view's hand
            p_win(hand + card) > p_win(hand, with one more turn)
        This predicts the agent's own pickups well (AUC 0.90, and about the right
        number of them). Worked out once per view; None while it is being worked
        out (its own p_win estimates use the plain rule: any wanted card).
        """
        facts = self._view_facts(view)
        if 'take' in facts:
            return facts['take']
        facts['take'] = None
        hand = view.me.private_hand
        req_sets, req_runs = view.objective
        take = np.zeros((4, 13))
        if not view.me.is_down and req_sets + req_runs > 0:
            base, _ = self._find_best_seed_allocation(hand, req_sets, req_runs, view,
                                                      view.player_idx, extra_turns=1)
            available = self._get_available_tensor(view, hand, view.player_idx)
            for seed in self._parse_all_valid_seeds(hand, req_sets, req_runs):
                if seed['type'] == 'set':
                    cards = [(s, seed['target_rank']) for s in range(4)]
                else:
                    cards = [(seed['suit'], pos % 13) for pos in seed['missing_ranks']]
                for s, r in cards:
                    if take[s, r] or available[s, r] == 0:
                        continue
                    with_card = hand.copy()
                    add_card(with_card, s, r)
                    p, _ = self._find_best_seed_allocation(with_card, req_sets, req_runs,
                                                           view, view.player_idx)
                    take[s, r] = p > base
        facts['take'] = take
        # p_win estimates made while working it out used the plain rule: drop them
        facts.pop('allocations', None)
        return take

    def _allocate_seeds(self, hand_tensor, req_sets, req_runs, view, extra_turns=0):
        """
        The work behind _find_best_seed_allocation: p_win by the availability model
        (availability.py), and the planned melds.

        p_win counts every meld the cards could make, not just one planned meld per
        requirement, since players switch to whichever melds come together:
            p_win = sum_k P(k) * P_k(enough sets) * P_k(enough runs)
        where P(k) is the chance of k more turns. It is 0 for any k too short to
        gain the cards the plan below still needs.

        The plan (which cards are meant for melds, so the rest is deadwood) is
        chosen greedily as before, by each seed's average chance over the turns left.
        """
        seeds = self._parse_all_valid_seeds(hand_tensor, req_sets, req_runs)
        wanted = np.zeros((4, 13))
        for seed in seeds:
            if seed['type'] == 'set':
                wanted[:, seed['target_rank']] = 1
            else:
                for pos in seed['missing_ranks']:
                    wanted[seed['suit'], pos % 13] = 1
        # Only cards this hand still wants (the mask is judged for the view's hand)
        take = self._take_mask(view)
        model = Availability(view, self._view_facts(view)['belief'], hand_tensor, wanted,
                             extra_turns=extra_turns,
                             take=None if take is None else take * wanted)

        averages_seen = {}  # the same seed comes up again on each pass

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
            return averages_seen[key]

        needed_cards = 0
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
        return float(model.p_turns @ curve), slotted_mask

    def _calculate_avalanche_threat(self, view, player_idx, available_tensor, unknown_deck_size):
        """
        Chance (p_lose) that some opponent goes out on their next turn.

        A down opponent goes out if they can place all but one of their cards plus
        the card they take (_unlock_threat): the cards they hold weren't placeable
        when they last played and become so only as runs on the table grow. k is
        the share of the cards a stock draw could be that are Key Cards. An opponent who isn't down
        rarely goes down and out in one turn: undown_threat.
        """
        outs = sum(float(available_tensor[s, r]) for s in range(4) for r in range(13)
                   if self._is_key(view, s, r))
        k = min(1.0, outs / max(1.0, unknown_deck_size))

        p_safe = 1.0
        for i, opp in enumerate(view.players):
            if i == player_idx:
                continue
            if opp.is_down:
                threat = self._unlock_threat(view, player_idx, i, opp.hand_size, k)
            else:
                threat = self.undown_threat
            p_safe *= (1.0 - threat)

        return max(0.01, min(0.99, 1.0 - p_safe))

    def _run_end_facts(self, view):
        """The table's open run ends and the measured chance one grows in a turn."""
        facts = self._view_facts(view)
        if 'run_ends' not in facts:
            rates = load_params()['run_end_rate'][view.num_players]
            facts['run_ends'] = (open_run_ends(view.runs_on_table),
                                 rates[view.current_round_idx])
        return facts['run_ends']

    def _unlock_threat(self, view, player_idx, opponent_idx, hand_size, key_share):
        """
        The chance a down opponent goes out on their next turn (availability.py,
        down_opponent_threat). They get two looks at a placeable card: the
        upstream discard and the stock (taken as equally likely to fit). Their held cards weren't placeable when they last
        played; since then, and before they play again, other players' turns may
        grow the runs on the table, each end exposing a card they might hold.
        """
        ends, rate = self._run_end_facts(view)
        held = self._view_facts(view)['belief'].expected(opponent_idx)
        n = view.num_players
        turns_past = (player_idx - opponent_idx) % n       # since they last played
        turns_next = (opponent_idx - player_idx - 1) % n   # before they play again
        unlocked = 0.0
        beyond_held = []
        for (suit, rank), beyond in ends:
            unlocked += turns_past * float(held[suit, rank])
            if beyond is not None:
                b = min(1.0, float(held[beyond]))
                unlocked += turns_next * b
                beyond_held.append(b)
        chain = sum(beyond_held) / len(beyond_held) if beyond_held else 0.0
        # Two looks at a placeable card: the upstream discard (taken if it fits),
        # then the stock
        two_looks = 1.0 - (1.0 - key_share) ** 2
        return down_opponent_threat(hand_size, two_looks, rate * unlocked, chain)

    def _deadwood_unlocked(self, view, deadwood, deadwood_cards):
        """
        Expected number of deadwood cards that other players' run extensions make
        placeable while the agent sheds its deadwood (about one turn per card, so
        (players - 1) x deadwood turns by others). A card g places beyond a run end,
        not counting gap cards it holds itself, needs the end to grow g times.
        """
        ends, rate = self._run_end_facts(view)
        runs = [(int(r.suit), int(r.low), int(r.high)) for r in view.runs_on_table]
        if not runs or deadwood_cards == 0:
            return 0.0
        mean = rate * (view.num_players - 1) * deadwood_cards
        expected = 0.0
        for suit, rank, _ in faces(deadwood):
            gaps = []
            for run_suit, low, high in runs:
                if run_suit != suit:
                    continue
                for pos in ((0, 13) if rank == 0 else (rank,)):
                    if pos < low:
                        between = range(pos + 1, low)
                    elif pos > high:
                        between = range(high + 1, pos)
                    else:
                        continue
                    gaps.append(sum(1 for q in between if deadwood[suit, q] == 0))
            if gaps:
                expected += poisson_at_least(mean, min(gaps))
        return expected

    def select_action(self, state_id, view, legal):
        """
        Chooses by expected value (_decide), remembering the card taken from the
        discard pile so it is never discarded the same turn: a person wouldn't, and
        the pickup only takes a card it expects to keep.
        """
        action = self._decide(state_id, view, legal)
        if state_id == 'pickup_decision':
            taken = view.top_discard if action == PickDiscard() else None
            self._taken_this_turn = None if taken is None else (int(taken.suit), int(taken.rank))
        return action

    @staticmethod
    def _may_discard(hand_tensor, suit, rank, taken):
        """False for a copy of the card just taken, unless it is the only card in hand."""
        if taken != (suit, rank):
            return True
        return len(list(faces(hand_tensor))) == 1

    def _decide(self, state_id, view, legal):
        """
        Overrides the rule-based heuristics with a 1-Ply Stochastic Lookahead.

        - Discard Phase: Simulates the EV of the hand *after* dropping every legally discardable card.
        - Pickup Phase: Compares taking the top discard with the expected EV of a
          stock draw, each followed by the best discard (_discard_beats_stock).
        - May-I Phase: Compares baseline EV against the EV of expanding the hand,
          minus the dynamic expected risk of the blind stock card.
        - Go Down Phase: Compares the EV of waiting with the EV of going down and
          placing every Key Card (which also opens the table to opponents).

        Rationale: Converts static rules into dynamic, localized math. The bot
        "feels" the weight of every action by looking exactly one turn into the future.
        """
        self._facts = None  # the game may have changed since the last decision
        player_idx = view.player_idx
        player = view.me
        hand_tensor = player.private_hand
        discard_top = view.top_discard

        chasing = state_id == 'discard_phase' or (
            state_id in ('pickup_decision', 'may_i_decision') and discard_top is not None)
        if (self.objective_first and chasing and not player.is_down
                and not view.check_hand_objective(player_idx)):
            return self._chase_objective(state_id, view, player_idx, legal)

        # ==========================================
        # 1. PREDATORY DISCARD (1-Ply Lookahead)
        # ==========================================
        if state_id == 'discard_phase':
            best_discard = None
            best_future_ev = -float('inf')

            # Simulate the future for every card in hand (but the card just taken)
            for card in player.hand_list:
                suit, rank = int(card.suit), int(card.rank)
                if not self._may_discard(hand_tensor, suit, rank, self._taken_this_turn):
                    continue
                # Create the hypothetical future (Hand MINUS this card)
                hypo_tensor = hand_tensor.copy()
                remove_card(hypo_tensor, suit, rank)

                # Ask the EV Engine how good this resulting hand is
                future_ev = self._evaluate_hand_state(hypo_tensor, view, player_idx)

                if future_ev > best_future_ev:
                    best_future_ev = future_ev
                    best_discard = Discard(card.suit, card.rank)

            if best_discard is not None:
                return best_discard

        # ==========================================
        # 2. PICKUP DECISION (Full Turn Lookahead)
        # ==========================================
        elif state_id == 'pickup_decision' and discard_top:
            if PickDiscard() in legal:
                if self._discard_beats_stock(view, hand_tensor, player_idx, discard_top):
                    return PickDiscard()
            return PickStock()

        # ==========================================
        # 3. MAY-I DECISION (The Virtual Turn Expansion)
        # ==========================================
        elif state_id == 'may_i_decision' and discard_top:
            # player_idx is the player being offered the May-I
            hand_tensor = view.me.private_hand

            # 1. Baseline: the hand as it is
            baseline_ev = self._evaluate_hand_state(hand_tensor, view, player_idx,
                                                    extra_turns=0)

            hypo_tensor = hand_tensor.copy()
            suit, rank = int(discard_top.suit), int(discard_top.rank)
            add_card(hypo_tensor, suit, rank)

            # 2. Pickup: the hand with the card, plus one extra turn's chances for the
            # May-I's blind stock card
            with_card = self._outlook(hypo_tensor, view, player_idx, extra_turns=1)
            pickup_ev = with_card['ev']

            # The blind penalty card stays in hand unless we go out, and like the rest
            # of our hand it is weighed against each opponent.
            stock_pts = self._get_expected_stock_value(view, hand_tensor, player_idx)
            ev_cost_of_blind_card = (self.risk_weight * (view.num_players - 1) * stock_pts
                                     * (1.0 - with_card['p_out']))

            # 3. Call if the extra card is worth more than the blind stock card costs
            if (pickup_ev - ev_cost_of_blind_card) > baseline_ev:
                return CallMayI()
            return Pass()

        # ==========================================
        # 4. GO DOWN DECISION (The Tactical Sandbag)
        # ==========================================
        elif state_id == 'go_down_decision':
            if any(isinstance(a, GoDown) for a in legal) and self._holding_back(view, player_idx):
                return Wait()
            if any(isinstance(a, GoDown) for a in legal):
                if self._last_one_up(view, player_idx):
                    return self._best_go_down(view.lookahead(), player_idx,
                                              [a for a in legal if isinstance(a, GoDown)])[1]

                # Both options are scored after this turn's best discard, as in the
                # pickup: waiting keeps the table locked, going down (in the best
                # way) sheds cards but opens the table to opponents.
                wait_ev = self._best_discard_ev(hand_tensor, view, player_idx)
                options = [a for a in legal if isinstance(a, GoDown)]
                go_down_ev, best = self._best_go_down(view.lookahead(), player_idx, options)
                if go_down_ev > wait_ev:
                    return best
            return Wait()

        # ==========================================
        # 5. FALLBACK (Table Play & Edge Cases)
        # ==========================================
        # Let the base HeuristicAgent handle playing on table melds,
        # as those are strictly rule-bound actions that don't require EV simulation.
        return super().select_action(state_id, view, legal)


class BayesianAgent(ProbabilisticAgent):
    """
    Designed but not built: experiments found that awareness of opponents' hands is
    worth little that an agent can use in play (bayesian_agent_theory.md, Section 8).
    The design:

    Belief tensor
        4 suits x 13 ranks x (N players + 3) layers: one per player, plus the
        stock, the discard pile and the table melds. Each cell is the expected
        number of copies (0-2) of that card in that place. Every card's copies
        sum to 2 across the layers, and each player's layer sums to their hand size.

    Updates
        - After the deal: each unknown card is spread over the opponents' hands
          and the stock as for 11 cards dealt without replacement from 104.
        - Own hand, the top discard and the table melds are known exactly.
        - An opponent's pickup or May-I places that card in their hand, and a
          likelihood matrix for the kind of objective (52 x 52, P(other card in
          hand | card picked up), built from a few parameters, allowing for low
          cards picked up just to shed points) raises the chance of related cards
          in their hand.
        - An opponent's discard uses the matching likelihood the other way: cards
          related to the discard become less likely in their hand.
        - After every update, all layers are rebalanced so both sums still hold.
        The parameters are tuned first on belief accuracy (replaying recorded
        games), then a few on play.

    Decisions
        - Pickup: score every possible meld (208 sets, 44 runs) by how likely the
          agent is to complete it. Cards on the table are gone, buried discards are
          locked until the stock is rebuilt, cards in upstream opponents' partial
          melds are unlikely, and own cards are certain. Take the discard if it
          raises the hand's potential more than an average stock card would.
        - Discard: the same in reverse.
        - May-I: as pickup, but counting the penalty card and needing a larger gain.
        - Going down: weigh opponents' estimated progress and, once down, deadwood.
        - Placing Key Cards: avoid unlocking an opponent's hand, or occasionally
          unlock one to make another opponent bust.
    """
    pass
