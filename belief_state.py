"""
Where one player believes every card is: the belief tensor designed for the
BayesianAgent (bayesian_agent_theory.md), in its counting-only form.

The tensor has one layer per place (each player's hand, then the stock, the
discard pile and the table melds); each cell is the expected number of copies
(0-2) of a card in that place. Layers use the project's 4 x 14 card-count format
(tensors.py): the Ace appears in columns 0 and 13, and sums use columns 0-12.

Counting only: a card is placed exactly when the player has seen where it is
(their own hand, the table, the discard pile, and cards an opponent picked up and
has not discarded or laid since). Every other copy is spread over the places that
hold unseen cards (opponents' unknown cards and the stock) in proportion to how
many unseen cards each holds. Nothing is inferred from opponents' choices:
that was the Bayesian step, which was not built.

Built from a PlayerView, so it uses public information and the player's own hand
only. It is recomputed from the view at each decision rather than updated move by
move, so it cannot drift out of step with the game.
"""
import numpy as np

from tensors import add_card

COPIES = 2  # a double deck holds two of every card


def _mirror_aces(tensor):
    """Copies column 0 (Aces) into column 13, the format used throughout the project."""
    tensor[:, 13] = tensor[:, 0]
    return tensor


class BeliefState:
    """The counting-only belief tensor for the player a PlayerView belongs to."""

    def __init__(self, view):
        self.view = view
        self.player_idx = view.player_idx
        self.num_players = view.num_players
        self.stock = self.num_players       # layer indices after the players' own
        self.discard = self.num_players + 1
        self.table = self.num_players + 2

        own = view.me.private_hand.astype(np.int16)
        table = view.table_sets.astype(np.int16) + view.table_runs
        pile = np.zeros((4, 14), dtype=np.int16)
        for card in view.discard_pile:
            add_card(pile, int(card.suit), int(card.rank))
        buried = view.dead_cards.astype(np.int16)

        # Cards each opponent is known to hold: picked up, and not since discarded or laid
        self.known = {i: np.clip(view.player_pickup_counts[i].astype(np.int16)
                                 - view.player_discard_counts[i]
                                 - view.player_laid_counts[i], 0, None)
                      for i in range(self.num_players) if i != self.player_idx}
        known_total = sum(self.known.values(), np.zeros((4, 14), dtype=np.int16))

        # Seen outside the player's own hand, with the top discard counted as unseen
        # if it can be taken (as the ProbabilisticAgent counts it)
        self._outside_hand = table + buried + known_total

        self.unseen = np.clip(COPIES - (own + table + pile + known_total), 0, COPIES)

        # How many unseen cards each place holds
        hand_sizes = [p.hand_size for p in view.players]
        self.hidden_slots = {i: max(0, hand_sizes[i] - int(self.known[i][:, :13].sum()))
                             for i in self.known}
        self.hidden_slots[self.stock] = view.stock_size

        self.layers = np.zeros((self.num_players + 3, 4, 14))
        self.layers[self.player_idx] = own
        self.layers[self.discard] = pile
        self.layers[self.table] = table
        total_slots = sum(self.hidden_slots.values())
        for place, slots in self.hidden_slots.items():
            share = slots / total_slots if total_slots else 0.0
            exact = self.known[place] if place in self.known else 0
            self.layers[place] = exact + self.unseen * share
        for layer in self.layers:
            _mirror_aces(layer)

    # --- Queries ---

    def expected(self, place):
        """Expected copies of every card in a place (a 4 x 14 tensor)."""
        return self.layers[place]

    def place_size(self, place):
        """Expected number of cards in a place."""
        return float(self.layers[place][:, :13].sum())

    def available(self, hand=None):
        """
        Copies (0-2) of each card the player could still get: the unseen cards plus
        the top discard if it can be taken, given `hand` (a 4 x 14 tensor; the real
        hand by default, or a hypothetical one when trying out a move).
        """
        hand = self.view.me.private_hand if hand is None else hand
        return np.clip(COPIES - (self._outside_hand + hand), 0, COPIES)

    def known_held(self, opponent_idx):
        """Cards an opponent is known to hold (a 4 x 14 count tensor)."""
        return self.known[opponent_idx]

    # --- What the availability model asks (each belief answers in its own way) ---

    def drawable(self, hand=None):
        """
        Copies (0-2) of each card a stock draw could be (a 4 x 14 tensor). Counting
        only can't tell the stock from opponents' unknown cards, so it is every
        card the player could still get.
        """
        return self.available(hand)

    def locate(self, unseen):
        """
        Where the copies in `unseen` (a 4 x 13 tensor of cards the player hasn't
        seen) are: {place: 4 x 13 expected copies} for each opponent and the stock.
        Counting only: in proportion to how many unseen cards each place holds.
        """
        total_slots = sum(self.hidden_slots.values())
        return {place: unseen * (slots / total_slots if total_slots else 0.0)
                for place, slots in self.hidden_slots.items()}

    def let_go(self, opponent_idx):
        """
        How likely an opponent is to discard each card they might hold (1 = as
        likely as any other; a scalar or a 4 x 13 tensor). Counting only knows
        nothing of their targets, so every card is equally likely.
        """
        return 1.0

    def take_chance(self, player_idx, average):
        """
        The chance a player takes the top discard when they may (a scalar or a
        4 x 13 tensor by card). Counting only: the measured average rate.
        """
        return average

    def may_i_chance(self, player_idx, average):
        """
        The chance a player calls May-I for a discard when offered (a scalar or a
        4 x 13 tensor by card). Counting only: the measured average rate.
        """
        return average
