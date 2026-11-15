"""
What one player is allowed to know: their own hand plus everything public.

Agents receive a PlayerView instead of the GameContext, so they cannot see
opponents' hands or the order of the stock. Public card-count tensors are
read-only views of the live game. For look-ahead, lookahead() returns a copy
of the game in which the hidden cards have been reshuffled.
"""
import random
from dataclasses import dataclass

from game_context import GameContext, TableRun, TableSet


@dataclass(frozen=True)
class OpponentInfo:
    """The public facts about another player."""
    player_id: int
    hand_size: int
    is_down: bool
    score: int
    may_is_used: int


def _read_only(array):
    view = array.view()
    view.flags.writeable = False
    return view


class PlayerView:
    """The game as seen by one player (see the module docstring)."""

    def __init__(self, ctx: GameContext, player_idx: int):
        self._ctx = ctx
        self.player_idx = player_idx
        self.config = ctx.config
        self.num_players = ctx.num_players
        # Public card counts (read-only views of the live game)
        self.table_sets = _read_only(ctx.table_sets)
        self.table_runs = _read_only(ctx.table_runs)
        self.dead_cards = _read_only(ctx.dead_cards)
        self.player_pickup_counts = _read_only(ctx.player_pickup_counts)
        self.player_discard_counts = _read_only(ctx.player_discard_counts)
        self.player_laid_counts = _read_only(ctx.player_laid_counts)
        self.player_thrown_back_counts = _read_only(ctx.player_thrown_back_counts)

    # --- Round state ---

    @property
    def current_round_idx(self):
        return self._ctx.current_round_idx

    @property
    def current_circuit(self):
        return self._ctx.current_circuit

    @property
    def active_player_idx(self):
        return self._ctx.active_player_idx

    @property
    def dealer_idx(self):
        return self._ctx.dealer_idx

    @property
    def objective(self):
        """(sets needed, runs needed) for this round."""
        return self.config.objective_map[self.current_round_idx]

    # --- Players ---

    @property
    def me(self):
        """This player's own Player object (to read, not to change)."""
        return self._ctx.players[self.player_idx]

    @property
    def players(self):
        """Every seat: this player's own Player object, and OpponentInfo for the others."""
        return [p if i == self.player_idx else
                OpponentInfo(i, len(p.hand_list), p.is_down, p.score, p.may_is_used)
                for i, p in enumerate(self._ctx.players)]

    # --- Stock and discard pile ---

    @property
    def stock_size(self):
        return len(self._ctx.deck)

    @property
    def discard_pile(self):
        """Every card in the discard pile, bottom first (all were seen face up)."""
        return tuple(self._ctx.discard_pile)

    @property
    def top_discard(self):
        return self._ctx.discard_pile[-1] if self._ctx.discard_pile else None

    @property
    def top_discard_available(self):
        return self._ctx.top_discard_available

    @property
    def top_discard_thrown_back(self):
        """Whether the top discard is the card its discarder had just drawn from the stock."""
        return self._ctx.top_discard_thrown_back

    @property
    def sets_on_table(self):
        """Copies of the sets on the table (rank, cards, who laid them)."""
        return tuple(TableSet(s.rank, list(s.cards), s.owner) for s in self._ctx.sets_on_table)

    @property
    def runs_on_table(self):
        """Copies of the runs on the table (suit, ends, cards, who laid them)."""
        return tuple(TableRun(r.suit, r.low, r.high, list(r.cards), r.owner)
                     for r in self._ctx.runs_on_table)

    # --- Rules queries ---

    def check_hand_objective(self, player_idx):
        """Whether this player's own hand holds the objective."""
        self._require_self(player_idx)
        return self._ctx.check_hand_objective(player_idx)

    def is_key_card(self, suit, rank):
        return self._ctx.is_key_card(suit, rank)

    def can_extend_run(self, suit, rank):
        return self._ctx._can_extend_run(suit, rank)

    def placement_destinations(self, suit, rank):
        return self._ctx.placement_destinations(suit, rank)

    # --- Look-ahead ---

    def lookahead(self, seed=0):
        """
        A copy of the game for trying out moves: public information and this
        player's hand are exact, while the cards they cannot see (opponents'
        hands and the stock) are reshuffled among those places, keeping every
        hand size. It has its own random generator, so it never affects the
        real game.
        """
        copy = self._ctx.clone()
        rng = random.Random(seed)
        others = [p for i, p in enumerate(copy.players) if i != self.player_idx]
        hidden = list(copy.deck) + [card for p in others for card in p.hand_list]
        rng.shuffle(hidden)
        for p in others:
            size = len(p.hand_list)
            p.hand_list.clear()
            p.private_hand.fill(0)
            p.receive_cards(hidden[:size])
            hidden = hidden[size:]
        copy.deck = hidden
        copy.seed, copy.rng = None, rng
        return copy

    def _require_self(self, player_idx):
        if player_idx != self.player_idx:
            raise ValueError(f"Player {self.player_idx} cannot inspect player {player_idx}'s hand.")
