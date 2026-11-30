"""
EXPERIMENT ONLY: the OpenHandAgent and its truth belief (bayesian_agent_theory.md,
Sections 4 and 5, stage 3). Never use in a real game: this is the only code that
reads the hidden game state.

The OpenHandAgent is the ProbabilisticAgent with a different belief. It knows every
opponent's hand and the stock's contents, but not the stock's order, so it sets a
ceiling for what awareness of the rest of the game can be worth with this decision
method. Step 3a (behaviour=False): where the cards are, with the same uniform behaviour
as the counting belief. Step 3b (behaviour=True): opponents who aren't down let
cards go and take them according to the behaviour model (behaviour.py) applied to
their true hands, as the BayesianAgent (not built) would have applied it to inferred ones.

Look-ahead views (PlayerView.lookahead) reshuffle the hidden cards, so the truth is
read from the real game, kept at each decision; everything public (the table, the
discard pile, the player's own hand) comes from the view being evaluated.
"""
import numpy as np

import behaviour
from agents import ProbabilisticAgent
from belief_state import BeliefState, _mirror_aces


def _counts(cards):
    tensor = np.zeros((4, 14))
    for card in cards:
        tensor[int(card.suit), int(card.rank) % 13] += 1
    return _mirror_aces(tensor)


class TruthBelief(BeliefState):
    """
    Where every card really is. `unseen` (cards whose place the player hasn't
    seen) is the same as for counting only, so the two beliefs differ only in
    where those cards are.
    """

    def __init__(self, view, game, behaviour_model=False):
        super().__init__(view)
        self.behaviour_model = behaviour_model
        self._kind = behaviour.objective_kind(*view.objective)
        self._cache = {}
        self._true = {}
        for i in self.known:
            hand = game.players[i].private_hand.astype(float).copy()
            self._true[i] = np.clip(hand - self.known[i], 0, None)   # their unseen cards
            self.layers[i] = hand
        self._true[self.stock] = _counts(game.deck)
        self.layers[self.stock] = self._true[self.stock]
        # The top discard counts as drawable, as in available(): it can be taken
        own = view.me.private_hand.astype(float)
        self._top = np.clip(self.available(own) - self.unseen, 0, None)

    def known_held(self, opponent_idx):
        """An opponent's whole hand: every card in it is known."""
        return self.layers[opponent_idx]

    def drawable(self, hand=None):
        """What a stock draw could be: the stock's real contents (plus the top discard)."""
        hand = self.view.me.private_hand if hand is None else hand
        added = np.clip(hand - self.view.me.private_hand, 0, None)
        return np.clip(self._true[self.stock] + self._top - added, 0, None)

    def locate(self, unseen):
        """Each unseen copy where it really is (in proportion, if `unseen` is reduced)."""
        total = sum(t[:, :13] for t in self._true.values())
        counting = super().locate(unseen)
        where = {}
        for place in self.hidden_slots:
            with np.errstate(divide='ignore', invalid='ignore'):
                share = np.where(total > 0, self._true[place][:, :13] / total, 0.0)
            # A card the truth can't place (none hidden) keeps the counting share
            where[place] = np.where(total > 0, unseen * share, counting[place])
        return where

    # --- Behaviour (step 3b): the behaviour model on each player's true hand ---

    def _modelled(self, player_idx):
        """True if the behaviour model applies: an opponent who isn't down (as fitted)."""
        return (self.behaviour_model and player_idx != self.player_idx
                and not self.view.players[player_idx].is_down)

    def _answer(self, question, player_idx, compute):
        key = (question, player_idx)
        if key not in self._cache:
            self._cache[key] = compute(self.layers[player_idx][:, :13])
        return self._cache[key]

    def let_go(self, opponent_idx):
        if not self._modelled(opponent_idx):
            return super().let_go(opponent_idx)
        return self._answer('let_go', opponent_idx,
                            lambda hand: behaviour.let_go(hand, self._kind, self.view.config))

    def take_chance(self, player_idx, average):
        if not self._modelled(player_idx):
            return super().take_chance(player_idx, average)
        return self._answer('take', player_idx, lambda hand: behaviour.take_chance(
            hand, self._kind, self.view.config, 'take'))

    def may_i_chance(self, player_idx, average):
        if not self._modelled(player_idx):
            return super().may_i_chance(player_idx, average)
        return self._answer('may_i', player_idx, lambda hand: behaviour.take_chance(
            hand, self._kind, self.view.config, 'may_i'))


class OpenHandAgent(ProbabilisticAgent):
    """The ProbabilisticAgent with the truth belief (experiment only)."""

    def __init__(self, *args, behaviour=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.behaviour = behaviour
        self._game = None

    def select_action(self, state_id, view, legal):
        self._game = view._ctx          # the privileged part: the real game
        return super().select_action(state_id, view, legal)

    def _make_belief(self, view):
        return TruthBelief(view, self._game, behaviour_model=self.behaviour)
