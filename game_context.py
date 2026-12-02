"""
The state of a game of Joe and the rules that change it (see rules.md).
The engines (engine.py, fast_engine.py) decide whose decision it is; this module
holds the cards, applies each action, lists the legal actions and scores rounds.
"""
import random
from dataclasses import dataclass, field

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
from cards import Rank, Suit, create_double_deck
from config import JoeConfig
from melds import find_all_melds, find_melds, meld_cards
from player import Player
from tensors import add_card, remove_card

ACE_LOW = 0
ACE_HIGH = 13


@dataclass(slots=True)
class TableRun:
    """
    One run on the table: its suit, end positions, cards (low end first) and the
    player who laid it. Positions follow the 14-column tensor layout: 0 = Ace
    (low), 1 = Two, ..., 12 = King, 13 = Ace (high). A run can only grow at its
    ends (rules.md Section 6).
    """
    suit: int
    low: int
    high: int
    cards: list = field(default_factory=list)
    owner: int | None = None


@dataclass(slots=True)
class TableSet:
    """One set on the table: its rank, cards and the player who laid it."""
    rank: int
    cards: list = field(default_factory=list)
    owner: int | None = None


def _run_positions(rank: int) -> tuple:
    """The run positions a card of this rank can occupy. An Ace (0 or 13) can be either end."""
    if rank in (ACE_LOW, ACE_HIGH):
        return (ACE_LOW, ACE_HIGH)
    return (rank,)


class GameContext:
    """
    The single source of truth for one game: stock, discard pile, players' hands,
    melds on the table, and whose turn it is. Every card move goes through here.

    Card-count tensors are 4 suits x 14 columns: 0 = Ace (low), 1 = Two, ...,
    12 = King, 13 = Ace (high). An Ace is counted in both column 0 and column 13.
    """

    def __init__(self, num_players=4, config=None, seed=None):
        """
        `seed` makes the game reproducible: it fixes the first dealer and each
        round's deal (each round seeded on its own, so deals stay the same even
        when different play leads to different stock rebuilds). With no seed,
        Python's global random generator is used.
        """
        self.num_players = num_players
        self.config = config if config is not None else JoeConfig()
        self.seed = seed
        self.rng = random.Random(seed) if seed is not None else random
        self.deck = create_double_deck()  # Returns 104 cards
        self.discard_pile = []

        self.players = [Player(player_id=i) for i in range(num_players)]

        # Cards in sets and in runs on the table (counts per card)
        self.table_sets = np.zeros((4, 14), dtype=np.int8)
        self.table_runs = np.zeros((4, 14), dtype=np.int8)
        # Each meld on the table as its own record; table_sets and table_runs above are
        # their running totals.
        self.sets_on_table: list[TableSet] = []
        self.runs_on_table: list[TableRun] = []
        # Discards that can no longer be taken: everything in the pile except an available top card
        self.dead_cards = np.zeros((4, 14), dtype=np.int8)
        # Per player [player, suit, column]: how many times each card was discarded, picked
        # up (including May-Is) or laid on the table (going down or placing) this round.
        # All public. Capped at 10.
        self.player_discard_counts = np.zeros((4, 4, 14), dtype=np.int8)
        self.player_pickup_counts = np.zeros((4, 4, 14), dtype=np.int8)
        self.player_laid_counts = np.zeros((4, 4, 14), dtype=np.int8)
        # Per player: how many times each card was thrown back, that is discarded on
        # the turn it was drawn from the stock. Public (everyone sees whether the
        # discard is the card just drawn); also counted in player_discard_counts.
        self.player_thrown_back_counts = np.zeros((4, 4, 14), dtype=np.int8)

        # Game State Markers
        self.active_player_idx = 0
        self.dealer_idx = 0
        self.current_round_idx = 0
        self.turns_this_round = 0
        self.may_i_target_idx = None
        # Who discarded the top card of the discard pile; None for the opening upcard.
        self.top_discarder_idx = None
        # True between choosing the stock and drawing from it (while May-Is are offered).
        self.stock_draw_pending = False
        # Whether the top discard can be taken. False once it has been taken and the
        # card beneath exposed: that card stays buried (see dead_cards).
        self.top_discard_available = True
        # Whether the top discard was thrown back (the card its discarder had just
        # drawn from the stock). Public.
        self.top_discard_thrown_back = False
        # The card the active player drew from the stock this turn, if any
        self.stock_card_this_turn = None
        # How the last round ended: 'out', 'stalemate' or 'cap' (see calculate_scores),
        # with each player's final hand and down status, and the circuits it lasted.
        # The next deal replaces the live hands, so these keep the round's end state.
        self.last_round_result = None
        self.last_round_hands = []
        self.last_round_down = []
        self.last_round_circuits = 0

    # --- Turn Management ---

    @property
    def active_player(self):
        """Returns the Player object for the current turn."""
        return self.players[self.active_player_idx]

    @property
    def current_circuit(self):
        """Turns started this round divided by the number of players (rounded down)."""
        return self.turns_this_round // self.num_players

    def execute_deal(self):
        """
        Resets the board, shuffles deck, deals 11 cards to each player, and flips one to discard.
        """
        self.turns_this_round = 0

        # --- FULL BOARD RESET FOR NEW ROUND ---
        self.deck = create_double_deck()
        self.discard_pile.clear()

        self.table_sets.fill(0)
        self.table_runs.fill(0)
        self.sets_on_table.clear()
        self.runs_on_table.clear()
        self.dead_cards.fill(0)

        self.player_discard_counts.fill(0)
        self.player_pickup_counts.fill(0)
        self.player_laid_counts.fill(0)
        self.player_thrown_back_counts.fill(0)
        self.top_discard_thrown_back = False
        self.stock_card_this_turn = None

        for player in self.players:
            player.hand_list.clear()
            player.private_hand.fill(0)
            player.is_down = False
            player.may_is_used = 0
            # Note: player.score is intentionally preserved across rounds!

        # 1. Shuffle
        if self.seed is not None:
            random.Random(self.seed * 1000 + self.current_round_idx).shuffle(self.deck)
        else:
            random.shuffle(self.deck)

        # 2. Deal 11 cards to each player from the top of the stock (the end of the list,
        # where draws are taken from too)
        for _ in range(11):
            for player in self.players:
                player.receive_cards([self.deck.pop()])

        # 3. Turn over the opening upcard (nobody discarded it)
        self.discard_pile.append(self.deck.pop())
        self.top_discarder_idx = None
        self.stock_draw_pending = False
        self.top_discard_available = True

    def rotate_player(self):
        """Passes the turn clockwise."""
        self.active_player_idx = (self.active_player_idx + 1) % self.num_players

    def choose_first_dealer(self):
        """The first dealer of a game is chosen at random (rules.md Section 2)."""
        self.dealer_idx = self.rng.randrange(self.num_players)
        self.active_player_idx = self.dealer_idx

    def rotate_dealer(self):
        """Passes the deal clockwise for a new round."""
        self.dealer_idx = (self.dealer_idx + 1) % self.num_players
        # The first turn's rotate_player() then hands play to the player after the dealer.
        self.active_player_idx = self.dealer_idx

    def count_turn(self):
        """Counts a new turn (see turns_this_round and current_circuit)."""
        self.turns_this_round += 1

    # --- Round end ---

    def table_is_closed(self):
        """
        True when no meld on the table can be extended, because every card that could
        extend one is already on the table (rules.md Section 1, "Closed Table"):
        for every set, all 8 cards of its rank are on the table (in any melds), and every
        run end is an Ace or both copies of the next card are on the table.
        """
        for suit in range(4):
            for rank in range(13):
                on_table = int(self.table_sets[suit, rank]) + int(self.table_runs[suit, rank])
                if on_table < 2 and self.placement_destinations(suit, rank):
                    return False
        return True

    def is_stalemate(self):
        """Every player is down and the table is closed (rules.md Section 8)."""
        return all(p.is_down for p in self.players) and self.table_is_closed()

    def round_cap_reached(self):
        """
        Engine safety net, not a rule: ends a round that has run for config.max_turns
        full circuits of the table. Such a round is scored normally.
        """
        return self.current_circuit >= self.config.max_turns

    def calculate_scores(self):
        """
        Scores the round (rules.md Sections 8 and 9), records how it ended
        (last_round_result: 'out', 'stalemate' or 'cap', plus the final hands),
        and advances to the next round.
        A player who has gone out ended the round, so it is never a stalemate.
        """
        if any(not p.hand_list for p in self.players):
            self.last_round_result = 'out'
        elif self.is_stalemate():
            self.last_round_result = 'stalemate'
        else:
            self.last_round_result = 'cap'

        self.last_round_hands = [list(p.hand_list) for p in self.players]
        self.last_round_down = [p.is_down for p in self.players]
        self.last_round_circuits = self.current_circuit

        if self.last_round_result != 'stalemate':
            for idx, player in enumerate(self.players):
                player.score += self.hand_penalty(idx)

        self.current_round_idx += 1

    # --- Stock & discard pile ---

    def _rebuild_stock_if_empty(self):
        """
        Rules.md Section 7: as soon as the stock is empty, every discard except the
        top card is shuffled into a new stock. Called straight after each stock draw.
        """
        if self.deck or len(self.discard_pile) <= 1:
            return
        top_card = self.discard_pile.pop()
        self.deck = self.discard_pile
        self.discard_pile = [top_card]
        self.rng.shuffle(self.deck)
        self.dead_cards.fill(0)
        if not self.top_discard_available:
            # An exposed card stays buried until it is covered again.
            add_card(self.dead_cards, int(top_card.suit), int(top_card.rank))

    def _draw_from_stock(self):
        """Takes the top stock card, rebuilding the stock at once if that emptied it."""
        if not self.deck:
            raise ValueError("Cannot draw from an empty stock.")
        card = self.deck.pop()
        self._rebuild_stock_if_empty()
        return card

    def _take_top_discard(self):
        """
        Takes the top discard. The card beneath it is exposed but stays buried: it was
        buried when covered, and the active player's next discard covers it again.
        """
        if not self.discard_pile or not self.top_discard_available:
            raise ValueError("The top discard cannot be taken.")
        card = self.discard_pile.pop()
        self.top_discard_available = False
        return card

    def execute_pickup_discard(self):
        """The active player takes the top discard."""
        card = self._take_top_discard()
        self.stock_card_this_turn = None
        self.active_player.receive_cards([card])
        self._record_action(self.player_pickup_counts, self.active_player_idx,
                            int(card.suit), int(card.rank))

    def choose_stock(self):
        """
        The active player declines the discard and will draw from the stock.
        Rules.md Section 5: the May-I is resolved first, then the active player
        draws (see draw_pending_stock_card).
        """
        self.stock_draw_pending = True
        self.start_may_i_checks()

    def draw_pending_stock_card(self):
        """Gives the active player their stock card once any May-I is resolved."""
        if self.stock_draw_pending:
            self.stock_draw_pending = False
            self.execute_pickup_stock()

    def execute_pickup_stock(self):
        """The active player draws the top stock card."""
        card = self._draw_from_stock()
        self.stock_card_this_turn = card
        self.active_player.receive_cards([card])

    def execute_may_i_call(self):
        """The May-I caller takes the top discard plus the top stock card."""
        discard_card = self._take_top_discard()
        penalty_card = self._draw_from_stock()

        interrupter = self.players[self.may_i_target_idx]
        interrupter.receive_cards([discard_card, penalty_card])
        interrupter.may_is_used += 1

        self._record_action(self.player_pickup_counts, self.may_i_target_idx,
                            int(discard_card.suit), int(discard_card.rank))

    # --- Objectives and tensor helpers ---

    def check_hand_objective(self, player_idx):
        """True if the player's hand holds this round's objective melds."""
        hand_tensor = self.players[player_idx].private_hand
        req_sets, req_runs = self.config.objective_map[self.current_round_idx]

        return find_melds(hand_tensor, req_sets, req_runs) is not None

    def _record_action(self, count_tensor, player_idx, suit, rank):
        """Adds one to a player's pickup or discard count for a card (capped at 10)."""
        add_card(count_tensor[player_idx], suit, rank)

    # --- Melds (see melds.py for the meld format and search) ---

    def go_down(self, player_idx, melds=None):
        """
        Lays the player's objective melds on the table and marks them as down.
        `melds` is the player's choice (see the meld format above); if None, the
        first valid combination is used. Raises ValueError, changing nothing, if
        the choice does not exactly meet the objective with cards in hand.
        """
        player = self.players[player_idx]
        req_sets, req_runs = self.config.objective_map[self.current_round_idx]

        if melds is None:
            melds = find_melds(player.private_hand, req_sets, req_runs)
            if melds is None:
                raise ValueError(f"Player {player_idx} cannot meet the objective.")
        melds = [tuple(m) for m in melds]

        kinds = [m[0] for m in melds]
        if kinds.count('set') != req_sets or kinds.count('run') != req_runs \
                or len(kinds) != req_sets + req_runs:
            raise ValueError(f"{melds} does not match the objective "
                             f"({req_sets} sets, {req_runs} runs).")

        # Work out every card first (runs before sets, so a set never takes a card a
        # run needs), and only then move anything.
        hand = player.private_hand.copy()
        laid = []
        for meld in sorted(melds, key=lambda m: m[0] != 'run'):
            cards = meld_cards(hand, meld)
            if cards is None:
                raise ValueError(f"Player {player_idx} does not hold the cards for {meld}.")
            for suit, rank in cards:
                remove_card(hand, suit, rank)
            laid.append((meld, cards))

        for meld, cards in laid:
            table = self.table_runs if meld[0] == 'run' else self.table_sets
            removed = []
            for suit, rank in cards:
                removed.append(player.remove_card(suit, rank))
                add_card(table, suit, rank)
                add_card(self.player_laid_counts[player_idx], suit, rank)
            if meld[0] == 'run':
                _, suit, start = meld
                self.runs_on_table.append(TableRun(suit, start, start + 3, removed, player_idx))
            else:
                self.sets_on_table.append(TableSet(meld[1], removed, player_idx))
        player.is_down = True

    def auto_place_cards(self, player_idx):
        """Goes down (if not already) with the first valid melds, then places every Key Card."""
        if not self.players[player_idx].is_down:
            self.go_down(player_idx)
        self._place_key_cards(player_idx)

    def _place_key_cards(self, player_idx):
        """
        Places every Key Card in the player's hand, preferring runs over sets.
        Repeats until nothing more fits, because placing one card can open a
        run end for another.
        """
        player = self.players[player_idx]
        placed = True
        while placed:
            placed = False
            for card in list(player.hand_list):
                suit, rank = int(card.suit), int(card.rank)
                destinations = self.placement_destinations(suit, rank)
                if destinations:
                    removed = player.remove_card(suit, rank)
                    # runs are listed after sets, so this prefers a run
                    self._place_on_table(player_idx, removed, destinations[-1])
                    placed = True

    def is_key_card(self, suit, rank):
        """True if a card can legally be placed on some meld on the table."""
        return bool(self.placement_destinations(suit, rank))

    def placement_destinations(self, suit, rank):
        """
        The distinct places a card can go: Destination.ON_SET, RUN_LOW_END and/or
        RUN_HIGH_END.
        Choosing between two sets of the same rank, or two runs that share the
        same end, never changes what can be placed later, so these three cover
        every meaningful choice.
        """
        destinations = []
        if np.any(self.table_sets[:, rank % 13] > 0):
            destinations.append(Destination.ON_SET)
        for end in (Destination.RUN_LOW_END, Destination.RUN_HIGH_END):
            if self._find_run_end(suit, rank, end) is not None:
                destinations.append(end)
        return destinations

    def _find_run_end(self, suit, rank, end):
        """
        Returns (run, position) for the first table run this card extends at the
        given end, or None. A low Ace end (position 0) and a high Ace end
        (position 13) are closed.
        """
        for run in self.runs_on_table:
            if run.suit != suit:
                continue
            for pos in _run_positions(rank):
                if end == Destination.RUN_LOW_END and pos == run.low - 1:
                    return run, pos
                if end == Destination.RUN_HIGH_END and pos == run.high + 1:
                    return run, pos
        return None

    def _can_extend_run(self, suit, rank):
        """True if this card can be placed at the end of a run on the table."""
        destinations = self.placement_destinations(suit, rank)
        return Destination.RUN_LOW_END in destinations or Destination.RUN_HIGH_END in destinations

    def _place_on_table(self, player_idx, card, destination):
        """Puts a player's card (already removed from their hand) onto a meld at the destination."""
        suit, rank = int(card.suit), int(card.rank)
        add_card(self.player_laid_counts[player_idx], suit, rank)
        if destination == Destination.ON_SET:
            # Any set of this rank: they are interchangeable (see placement_destinations).
            next(s for s in self.sets_on_table if s.rank == rank).cards.append(card)
            add_card(self.table_sets, suit, rank)
            return

        run, pos = self._find_run_end(suit, rank, destination)
        if destination == Destination.RUN_LOW_END:
            run.low = pos
            run.cards.insert(0, card)
        else:
            run.high = pos
            run.cards.append(card)
        add_card(self.table_runs, suit, rank)

    def execute_discard(self, player_idx, card_index):
        """Moves a card from the player's hand to the discard pile, burying the old top card."""
        # dead_cards holds every discard that can no longer be taken: everything in the
        # pile except an available top card.
        player = self.players[player_idx]
        card_to_discard = player.hand_list[card_index]

        # 1. Remove from player's hand
        player.remove_card(int(card_to_discard.suit), int(card_to_discard.rank), card_to_discard)

        # 2. Bury the current top card, unless it was already buried (exposed by a take)
        if self.discard_pile and self.top_discard_available:
            old_top = self.discard_pile[-1]
            add_card(self.dead_cards, int(old_top.suit), int(old_top.rank))

        # 3. Place the new card on top
        self.discard_pile.append(card_to_discard)
        self.top_discarder_idx = player_idx
        self.top_discard_available = True
        self._record_action(
            self.player_discard_counts,
            player_idx,
            int(card_to_discard.suit),
            int(card_to_discard.rank)
        )
        # Thrown back: the very card just drawn from the stock. Discarding the other
        # copy of it, kept in the hand, is not: the table sees a card leave the hand.
        # (A discard by face chooses the drawn copy: see EngineDriver._hand_index.)
        drawn = self.stock_card_this_turn
        self.top_discard_thrown_back = (
            drawn is not None and player_idx == self.active_player_idx
            and drawn.id == card_to_discard.id)
        if self.top_discard_thrown_back:
            self._record_action(self.player_thrown_back_counts, player_idx,
                                int(card_to_discard.suit), int(card_to_discard.rank))
        self.stock_card_this_turn = None

    def execute_table_play(self, player_idx: int, card_index: int, destination: int):
        """Moves one Key Card from the player's hand onto the chosen meld destination."""
        player = self.players[player_idx]
        card = player.hand_list[card_index]
        suit, rank = int(card.suit), int(card.rank)

        if destination not in self.placement_destinations(suit, rank):
            raise ValueError(f"{card} cannot be placed at destination {destination}.")

        self._place_on_table(player_idx, player.remove_card(suit, rank, card), destination)

    def start_may_i_checks(self):
        """Starts the May-I offer with the player immediately clockwise of the active player."""
        self.may_i_target_idx = (self.active_player_idx + 1) % self.num_players

    def advance_may_i_target(self):
        """Moves the offer to the next player clockwise."""
        self.may_i_target_idx = (self.may_i_target_idx + 1) % self.num_players

    def is_may_i_target_eligible(self):
        """Checks if the currently targeted player can legally call a May-I (rules.md Section 5)."""
        if self.may_i_target_idx is None:
            return False

        # The player who discarded the targeted card cannot May-I it back.
        # Nobody discarded the opening upcard, so this excludes no-one then.
        if self.may_i_target_idx == self.top_discarder_idx:
            return False

        target_player = self.players[self.may_i_target_idx]
        if target_player.is_down:
            return False

        if target_player.may_is_used >= self.config.max_may_is:
            return False

        return True

    def all_may_i_targets_checked(self):
        """True once the offer has gone all the way round back to the active player."""
        return self.may_i_target_idx == self.active_player_idx

    def clone(self):
        """
        A deep copy of the game state, so agents can try out moves (look-ahead)
        without changing the real game.
        """
        # Create a new instance passing the shared immutable config
        new_ctx = GameContext(num_players=self.num_players, config=self.config)
        new_ctx.seed, new_ctx.rng = self.seed, self.rng

        # Copy Lists
        new_ctx.deck = list(self.deck)
        new_ctx.discard_pile = list(self.discard_pile)

        # Copy Players using their internal clone method
        new_ctx.players = [p.clone() for p in self.players]

        # Copy NumPy Tensors
        new_ctx.table_sets = self.table_sets.copy()
        new_ctx.table_runs = self.table_runs.copy()
        new_ctx.sets_on_table = [TableSet(s.rank, list(s.cards), s.owner)
                                 for s in self.sets_on_table]
        new_ctx.runs_on_table = [TableRun(r.suit, r.low, r.high, list(r.cards), r.owner)
                                 for r in self.runs_on_table]
        new_ctx.dead_cards = self.dead_cards.copy()

        new_ctx.player_discard_counts = self.player_discard_counts.copy()
        new_ctx.player_pickup_counts = self.player_pickup_counts.copy()
        new_ctx.player_laid_counts = self.player_laid_counts.copy()
        new_ctx.player_thrown_back_counts = self.player_thrown_back_counts.copy()

        # Copy State Markers
        new_ctx.active_player_idx = self.active_player_idx
        new_ctx.dealer_idx = self.dealer_idx
        new_ctx.current_round_idx = self.current_round_idx
        new_ctx.turns_this_round = self.turns_this_round
        new_ctx.top_discarder_idx = self.top_discarder_idx
        new_ctx.stock_draw_pending = self.stock_draw_pending
        new_ctx.top_discard_available = self.top_discard_available
        new_ctx.top_discard_thrown_back = self.top_discard_thrown_back
        new_ctx.stock_card_this_turn = self.stock_card_this_turn
        new_ctx.may_i_target_idx = self.may_i_target_idx

        return new_ctx

    def get_oracle_truth(self, player_idx: int) -> np.ndarray:
        """
        The opponents' actual hands, for measuring how accurate an agent's beliefs
        are (agents must not use it to play). Shape (3, 4, 14): index 0 is the next
        player clockwise, then the one after, then the one after that. In a
        3-player game, index 2 is all zeros.
        """
        oracle_tensor = np.zeros((3, 4, 14), dtype=np.int8)

        for i in range(1, 4):  # Relative opponents: 1, 2, 3
            # Strict Zero-Padding for missing 4th player
            if i == 3 and self.num_players == 3:
                continue

            target_idx = (player_idx + i) % self.num_players

            # Map Opponent 1 to index 0, Opponent 2 to index 1, Opponent 3 to index 2
            oracle_tensor[i - 1] = self.players[target_idx].private_hand

        return oracle_tensor

    def hand_penalty(self, player_idx: int) -> int:
        """Penalty points for the cards currently in a player's hand (rules.md Section 9)."""
        return sum(self.config.card_penalty(card.rank)
                   for card in self.players[player_idx].hand_list)

    def legal_actions(self, player_idx: int, state_id: str) -> list:
        """
        The actions (see actions.py) the player may take at this decision.
        Each card appears once, however many copies of it the hand holds.
        """
        player = self.players[player_idx]

        if state_id == 'pickup_decision':
            actions = [PickStock()]
            if self.discard_pile and self.top_discard_available:
                actions.append(PickDiscard())
            return actions

        if state_id == 'may_i_decision':
            return [CallMayI(), Pass()]

        if state_id == 'go_down_decision':
            req_sets, req_runs = self.config.objective_map[self.current_round_idx]
            options = find_all_melds(player.private_hand, req_sets, req_runs)
            return [GoDown(tuple(melds)) for melds in options] + [Wait()]

        faces = sorted({(int(c.suit), int(c.rank)) for c in player.hand_list})

        if state_id == 'discard_phase':
            return [Discard(Suit(suit), Rank(rank)) for suit, rank in faces]

        if state_id == 'table_play_phase':
            return [Place(Suit(suit), Rank(rank), destination)
                    for suit, rank in faces
                    for destination in self.placement_destinations(suit, rank)] \
                + [EndTablePlay()]

        raise ValueError(f"Cannot list legal actions for unknown state: {state_id}")
