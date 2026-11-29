import unittest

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
from agents import HeuristicAgent, RandomAgent
from cards import Card, Rank, Suit
from config import JoeConfig
from game_context import GameContext
from player_view import PlayerView
from tensors import add_card
from tests.test_utils import ctx_with_hand, put_run, put_set


class TestBaselineAgents(unittest.TestCase):

    def setUp(self):
        """
        Sets up a mock configuration with an explicit objective map
        to ensure the engine's DFS knows what to search for.
        """
        self.config = JoeConfig()
        # Mocking the round objectives:
        # Round 0: [3,3] (2 sets, 0 runs)
        # Round 2: [4,4] (0 sets, 2 runs)
        self.config.objective_map = {
            0: (2, 0),
            2: (0, 2)
        }

    def test_random_agent_picks_legal_actions(self):
        """Verify RandomAgent only picks legal actions, and does pick each of them."""
        agent = RandomAgent()
        go_down = GoDown((('set', Rank.SEVEN), ('set', Rank.ACE)))
        legal = [go_down, Wait()]

        choices = set()
        # Run 100 times to ensure it stays legal and actually randomizes
        for _ in range(100):
            action = agent.select_action('go_down_decision', None, legal)
            self.assertIn(action, legal, f"RandomAgent chose an illegal action: {action}")
            choices.add(action)

        self.assertEqual(choices, set(legal), "RandomAgent never chose one of the actions.")

    def test_heuristic_agent_smart_discard_objective_aware(self):
        """Verify Discard heuristic respects specific round objectives."""
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4, config=self.config)
        p0 = ctx.players[0]

        p0.hand_list.clear()
        p0.private_hand.fill(0)

        card_7h1 = Card(Suit.HEARTS, Rank.SEVEN)
        card_7h2 = Card(Suit.HEARTS, Rank.SEVEN)
        card_9s = Card(Suit.SPADES, Rank.NINE)
        card_10s = Card(Suit.SPADES, Rank.TEN)

        p0.receive_cards([card_7h1, card_7h2, card_9s, card_10s])

        discard_7h = Discard(Suit.HEARTS, Rank.SEVEN)
        discard_9s = Discard(Suit.SPADES, Rank.NINE)
        discard_10s = Discard(Suit.SPADES, Rank.TEN)

        # --- Scenario A: Round 0 ([3,3] - Sets Only) ---
        ctx.current_round_idx = 0
        legal = ctx.legal_actions(0, 'discard_phase')
        action = agent.select_action('discard_phase', PlayerView(ctx, 0), legal)
        self.assertIn(
            action,
            [discard_9s, discard_10s],
            "In a [3,3] round, agent should discard run-neighbour cards and keep the 7s."
        )

        # --- Scenario B: Round 2 ([4,4] - Runs Only) ---
        ctx.current_round_idx = 2
        legal = ctx.legal_actions(0, 'discard_phase')
        action = agent.select_action('discard_phase', PlayerView(ctx, 0), legal)
        self.assertEqual(
            action,
            discard_7h,
            "In a [4,4] round, agent should discard set-neighbour cards and keep the Spades."
        )

    def test_heuristic_agent_may_i_logic_objective_aware(self):
        """Verify May-I heuristic only calls if the discard strictly completes a required meld."""
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4, config=self.config)
        p0 = ctx.players[0]

        legal = [CallMayI(), Pass()]

        def reset_hand_and_receive(cards):
            p0.hand_list.clear()
            p0.private_hand.fill(0)
            p0.receive_cards(cards)

        # --- Scenario A: Round 0 ([3,3] - Sets Only) ---
        ctx.current_round_idx = 0

        ctx.discard_pile = [Card(Suit.SPADES, Rank.EIGHT)]
        reset_hand_and_receive([
            Card(Suit.SPADES, Rank.NINE),
            Card(Suit.SPADES, Rank.TEN),
            Card(Suit.SPADES, Rank.JACK)
        ])
        action = agent.select_action('may_i_decision', PlayerView(ctx, 0), legal)
        self.assertEqual(action, Pass(), "In a [3,3] round, agent should PASS on a run-completing card.")

        ctx.discard_pile = [Card(Suit.HEARTS, Rank.SEVEN)]
        reset_hand_and_receive([Card(Suit.CLUBS, Rank.SEVEN), Card(Suit.DIAMONDS, Rank.SEVEN)])
        action = agent.select_action('may_i_decision', PlayerView(ctx, 0), legal)
        self.assertEqual(action, CallMayI(), "In a [3,3] round, agent should CALL on a set-completing card.")

    # =========================================================================
    # Go-down probability (_calculate_go_down_probability)
    # =========================================================================

    def test_dynamic_panic_early_game_baseline(self):
        """Verify the baseline go_down probability is a flat 50% in safe conditions."""
        from agents import HeuristicAgent
        from game_context import GameContext

        agent = HeuristicAgent()
        ctx = GameContext(num_players=4)

        # 12 actions / 4 players = Circuit 3 (True early game)
        # Pressure = 3 / 8.0 = 0.375. max(0.5, 0.375) == 0.5.
        ctx.turns_this_round = 12

        prob = agent._calculate_go_down_probability(PlayerView(ctx, 0), 0)

        self.assertEqual(prob, 0.5,
                         "Baseline go_down probability should be 0.5 in safe conditions.")

    def test_dynamic_panic_turn_pressure(self):
        """Verify the probability of going down scales linearly based on the dynamic patience threshold."""
        from agents import HeuristicAgent
        from game_context import GameContext

        agent = HeuristicAgent()
        ctx = GameContext(num_players=4)

        # 1. Round 3 (index 2) -> patience threshold is 10.0 circuits (8.0 + 2)
        ctx.current_round_idx = 2

        # 2. Set to 32 actions -> Circuit 8.
        # Pressure = 8 / 10.0 = 0.8
        ctx.turns_this_round = 32

        prob = agent._calculate_go_down_probability(PlayerView(ctx, 0), 0)

        self.assertEqual(prob, 0.8,
                         "Turn pressure should dynamically increase go_down probability to 0.8.")

    def test_dynamic_panic_opponent_threat(self):
        """Verify the probability spikes inversely to the size of a downed opponent's hand."""
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4)

        # 20 actions / 4 players = Circuit 5 (Safe on circuits)
        ctx.turns_this_round = 20

        # MOCK THREAT: Op1 is down and only has 2 cards left!
        # Math: 1.0 - (2 cards * 0.1) = 0.8 threat level
        ctx.players[1].is_down = True
        ctx.players[1].hand_list = [Card(Suit.SPADES, Rank.TWO), Card(Suit.HEARTS, Rank.THREE)]

        prob = agent._calculate_go_down_probability(PlayerView(ctx, 0), 0)

        self.assertAlmostEqual(prob, 0.8, places=2,
                               msg="Opponent threat should dynamically scale probability!")

    # =========================================================================
    # Pickup and May-I with partial melds
    # =========================================================================

    def test_heuristic_agent_pickup_accepts_partials(self):
        """
        Verify Standard Pickup accepts a card that extends a partial meld,
        even if it does not complete the objective.
        """
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4, config=self.config)
        p0 = ctx.players[0]

        # Scenario: Round 2 ([4,4] - Runs Only)
        ctx.current_round_idx = 2

        # Hand: 5 and 6 of Spades (Partial run of 2), plus an unrelated King
        # that would be discarded instead of the 7
        p0.hand_list.clear()
        p0.private_hand.fill(0)
        p0.receive_cards([Card(Suit.SPADES, Rank.FIVE), Card(Suit.SPADES, Rank.SIX),
                          Card(Suit.CLUBS, Rank.KING)])

        # Discard: 7 of Spades (Extends partial to 3, but does NOT complete a 4-card run)
        ctx.discard_pile = [Card(Suit.SPADES, Rank.SEVEN)]

        # Action Mask: 0 (Draw Stock), 1 (Pickup Discard)
        legal = [PickStock(), PickDiscard()]

        action = agent.select_action('pickup_decision', PlayerView(ctx, 0), legal)
        self.assertEqual(
            action,
            PickDiscard(),
            "Agent should pick up the 7 of Spades on its turn to build a partial 3-card run."
        )

    def test_heuristic_agent_may_i_refuses_partials(self):
        """
        Verify that before Round 4 the agent refuses a May-I for a card that only
        extends a partial meld without completing it.
        """
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4, config=self.config)
        p0 = ctx.players[0]

        # Scenario: Round 2 ([4,4] - Runs Only)
        ctx.current_round_idx = 2

        # Hand: 5 and 6 of Spades (Partial run of 2)
        p0.hand_list.clear()
        p0.private_hand.fill(0)
        p0.receive_cards([Card(Suit.SPADES, Rank.FIVE), Card(Suit.SPADES, Rank.SIX)])

        # Discard: 7 of Spades (Extends partial to 3, but does NOT complete a 4-card run)
        ctx.discard_pile = [Card(Suit.SPADES, Rank.SEVEN)]

        # Action Mask: 2 (May-I Call), 3 (May-I Pass)
        legal = [CallMayI(), Pass()]

        action = agent.select_action('may_i_decision', PlayerView(ctx, 0), legal)
        self.assertEqual(
            action,
            Pass(),
            "Agent should PASS on the May-I because 5-6-7 does not complete the 4-card objective."
        )

    def test_heuristic_agent_never_discards_the_card_it_just_took(self):
        """Even when the card just taken ties for the discard, another card goes."""
        hand = [Card(Suit.SPADES, Rank.KING), Card(Suit.HEARTS, Rank.SEVEN)]
        taken = Card(Suit.CLUBS, Rank.KING)
        for seed in range(20):
            agent = HeuristicAgent(random_seed=seed)
            ctx = ctx_with_hand(hand, round_idx=2, discard_top=taken)  # [4,4]
            self.assertEqual(agent.select_action('pickup_decision', PlayerView(ctx, 0),
                                                 [PickStock(), PickDiscard()]), PickStock())
            # Force the pickup as if the agent had chosen it, then discard
            agent._taken_this_turn = taken
            ctx.players[0].receive_cards([ctx.discard_pile.pop()])
            action = agent.select_action('discard_phase', PlayerView(ctx, 0),
                                         ctx.legal_actions(0, 'discard_phase'))
            self.assertEqual(action, Discard(Suit.SPADES, Rank.KING))

    def test_probabilistic_agent_never_discards_the_card_it_just_took(self):
        """The card taken this turn stays, even when it is the costliest card held."""
        hand = [Card(Suit.SPADES, Rank.FIVE), Card(Suit.SPADES, Rank.SIX)]
        taken = Card(Suit.CLUBS, Rank.KING)  # unrelated and expensive: the obvious discard
        from agents import ProbabilisticAgent
        ctx = ctx_with_hand(hand, round_idx=2, discard_top=taken)  # [4,4]
        agent = ProbabilisticAgent(random_seed=0)
        agent._taken_this_turn = (int(taken.suit), int(taken.rank))  # as if it took it
        ctx.players[0].receive_cards([ctx.discard_pile.pop()])
        action = agent.select_action('discard_phase', PlayerView(ctx, 0),
                                     ctx.legal_actions(0, 'discard_phase'))
        self.assertNotEqual(action, Discard(Suit.CLUBS, Rank.KING))

    def test_heuristic_agent_pickup_refuses_a_card_it_would_discard_straight_away(self):
        """A card that would be the next discard is left, so it isn't passed round the table."""
        hand = [Card(Suit.SPADES, Rank.FIVE), Card(Suit.SPADES, Rank.SIX)]
        # [4,4]: the 8 joins 5-6, but at the same level as them it is the most
        # expensive card, so it would be discarded again at once
        ctx = ctx_with_hand(hand, round_idx=2, discard_top=Card(Suit.SPADES, Rank.EIGHT))
        action = HeuristicAgent().select_action('pickup_decision', PlayerView(ctx, 0),
                                                [PickStock(), PickDiscard()])
        self.assertEqual(action, PickStock())

    def test_heuristic_agent_pickup_accepts_one_gap(self):
        """
        Verify the agent picks up a card that leaves a one-card gap in a run
        (an inside straight), since it is within 2 ranks of a held card.
        """
        agent = HeuristicAgent()
        ctx = GameContext(num_players=4, config=self.config)
        p0 = ctx.players[0]

        # Scenario: Round 2 ([4,4] - Runs Only)
        ctx.current_round_idx = 2

        # Hand: 5 and 6 of Spades (Partial run of 2), plus an unrelated King
        # that would be discarded instead of the 8
        p0.hand_list.clear()
        p0.private_hand.fill(0)
        p0.receive_cards([Card(Suit.SPADES, Rank.FIVE), Card(Suit.SPADES, Rank.SIX),
                          Card(Suit.CLUBS, Rank.KING)])

        # Discard: 8 of Spades (Creates a 1-gap: 5-6-[-]-8)
        ctx.discard_pile = [Card(Suit.SPADES, Rank.EIGHT)]

        # Action Mask: 0 (Draw Stock), 1 (Pickup Discard)
        legal = [PickStock(), PickDiscard()]

        action = agent.select_action('pickup_decision', PlayerView(ctx, 0), legal)
        self.assertEqual(
            action,
            PickDiscard(),
            "Agent should pick up the 8 of Spades on its turn to build a 1-gapped run."
        )


class TestHeuristicLiveMelds(unittest.TestCase):
    """A partial meld only counts while it can still be finished."""

    @staticmethod
    def _discard(ctx):
        legal = ctx.legal_actions(0, 'discard_phase')
        return HeuristicAgent(random_seed=1).select_action('discard_phase', PlayerView(ctx, 0),
                                                           legal)

    def test_a_run_counts_while_it_can_be_finished(self):
        hand = [Card(Suit.HEARTS, Rank.SIX), Card(Suit.HEARTS, Rank.SEVEN),
                Card(Suit.SPADES, Rank.NINE), Card(Suit.SPADES, Rank.TEN)]
        ctx = ctx_with_hand(hand, round_idx=2)  # [4,4]
        # Both pairs are live, so one of the more expensive Spades goes
        self.assertIn(self._discard(ctx), [Discard(Suit.SPADES, Rank.NINE),
                                           Discard(Suit.SPADES, Rank.TEN)])

    def test_a_dead_run_does_not_count(self):
        hand = [Card(Suit.HEARTS, Rank.SIX), Card(Suit.HEARTS, Rank.SEVEN),
                Card(Suit.SPADES, Rank.NINE), Card(Suit.SPADES, Rank.TEN)]
        ctx = ctx_with_hand(hand, round_idx=2)
        # Every run holding 6-7 of Hearts needs the 5 or the 8: all four copies are
        # in sets on the table
        put_set(ctx, Rank.FIVE, [Suit.HEARTS, Suit.HEARTS, Suit.SPADES])
        put_set(ctx, Rank.EIGHT, [Suit.HEARTS, Suit.HEARTS, Suit.CLUBS])
        self.assertIn(self._discard(ctx), [Discard(Suit.HEARTS, Rank.SIX),
                                           Discard(Suit.HEARTS, Rank.SEVEN)])

    def test_buried_discards_are_not_remembered(self):
        hand = [Card(Suit.HEARTS, Rank.SIX), Card(Suit.HEARTS, Rank.SEVEN),
                Card(Suit.SPADES, Rank.NINE), Card(Suit.SPADES, Rank.TEN)]
        ctx = ctx_with_hand(hand, round_idx=2)
        # The cards the Hearts need are all buried, but a player can't see that,
        # so both pairs still look alive and a more expensive Spade goes
        for rank in (Rank.FIVE, Rank.EIGHT):
            for _ in range(2):
                add_card(ctx.dead_cards, Suit.HEARTS, rank)
        self.assertIn(self._discard(ctx), [Discard(Suit.SPADES, Rank.NINE),
                                           Discard(Suit.SPADES, Rank.TEN)])

    def test_a_dead_set_does_not_count(self):
        hand = [Card(Suit.HEARTS, Rank.SEVEN), Card(Suit.SPADES, Rank.SEVEN),
                Card(Suit.SPADES, Rank.NINE), Card(Suit.DIAMONDS, Rank.NINE)]
        ctx = ctx_with_hand(hand, round_idx=0)  # [3,3]
        self.assertIn(self._discard(ctx), [Discard(Suit.SPADES, Rank.NINE),
                                           Discard(Suit.DIAMONDS, Rank.NINE)])
        # Every other 7 is on the table, so the pair of 7s can never become a set
        put_set(ctx, Rank.SEVEN, [Suit.HEARTS, Suit.SPADES, Suit.DIAMONDS, Suit.DIAMONDS,
                                  Suit.CLUBS, Suit.CLUBS])
        self.assertIn(self._discard(ctx), [Discard(Suit.HEARTS, Rank.SEVEN),
                                           Discard(Suit.SPADES, Rank.SEVEN)])


class TestHeuristicTablePlay(unittest.TestCase):
    """HeuristicAgent places Key Cards on runs when it can, otherwise on sets."""

    def setUp(self):
        self.ctx = GameContext(num_players=4)
        self.player = self.ctx.players[0]
        self.player.hand_list.clear()
        self.player.private_hand.fill(0)
        self.player.is_down = True
        # A set of 7s and the run ♠3-4-5-6 on the table.
        put_set(self.ctx, Rank.SEVEN, (Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS))
        put_run(self.ctx, Suit.SPADES, Rank.THREE, Rank.SIX)

    def choose(self):
        legal = self.ctx.legal_actions(0, 'table_play_phase')
        return HeuristicAgent(random_seed=0).select_action('table_play_phase', PlayerView(self.ctx, 0), legal)

    def test_prefers_a_run_over_a_set(self):
        self.player.receive_cards([Card(Suit.SPADES, Rank.SEVEN)])
        self.assertEqual(self.choose(), Place(Suit.SPADES, Rank.SEVEN, Destination.RUN_HIGH_END))

    def test_uses_a_set_when_no_run_fits(self):
        self.player.receive_cards([Card(Suit.HEARTS, Rank.SEVEN)])
        self.assertEqual(self.choose(), Place(Suit.HEARTS, Rank.SEVEN, Destination.ON_SET))

    def test_ends_table_play_when_nothing_fits(self):
        self.player.receive_cards([Card(Suit.HEARTS, Rank.KING)])
        self.assertEqual(self.choose(), EndTablePlay())


class TestHeuristicGoDownChoice(unittest.TestCase):
    """HeuristicAgent goes down with the melds that leave the least deadwood."""

    @staticmethod
    def choose(ctx, seed=0):
        """The GoDown the HeuristicAgent picks from player 0's options."""
        legal = ctx.legal_actions(0, 'go_down_decision')
        return HeuristicAgent(random_seed=seed)._choose_go_down(PlayerView(ctx, 0), 0, legal)

    @staticmethod
    def three(rank):
        return [Card(s, rank) for s in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS)]

    def test_keeps_the_lowest_value_cards_in_hand(self):
        # Laying 9s and Kings leaves three 7s (15 points), the lowest possible.
        ctx = ctx_with_hand(self.three(Rank.SEVEN) + self.three(Rank.NINE)
                            + self.three(Rank.KING))
        melds = self.choose(ctx)
        self.assertEqual(melds, GoDown((('set', Rank.NINE), ('set', Rank.KING))))

    def test_counts_cards_it_can_place_straight_afterwards(self):
        # A fourth 7 makes laying the 7s better: the extra 7 goes onto the set.
        ctx = ctx_with_hand(self.three(Rank.SEVEN) + [Card(Suit.CLUBS, Rank.SEVEN)]
                            + self.three(Rank.NINE) + self.three(Rank.TWO))
        melds = self.choose(ctx)
        self.assertEqual(melds, GoDown((('set', Rank.SEVEN), ('set', Rank.NINE))))

    def test_breaks_ties_at_random(self):
        # 9s, 10s and Jacks are all worth 10 points: every option leaves 30 points.
        ctx = ctx_with_hand(self.three(Rank.NINE) + self.three(Rank.TEN)
                            + self.three(Rank.JACK))
        chosen = {self.choose(ctx, seed) for seed in range(20)}
        self.assertGreater(len(chosen), 1)


class TestPlaceableInSequence(unittest.TestCase):
    """Deadwood that can go onto the table, card after card, is not deadwood."""

    @staticmethod
    def placed(hand, run=None, set_rank=None):
        from agents import ProbabilisticAgent
        from tensors import faces
        ctx = ctx_with_hand(hand)
        if run:
            put_run(ctx, *run)
        if set_rank is not None:
            put_set(ctx, set_rank, [Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS])
        view = PlayerView(ctx, 0)
        agent = ProbabilisticAgent(random_seed=0)
        agent._facts = None
        tensor = agent._placeable_in_sequence(view, view.me.private_hand)
        return sorted((s, r, c) for s, r, c in faces(tensor))

    def test_a_card_opened_up_by_another_follows_it(self):
        # Run 5-8 of Spades: the 9 goes on, then the 10; the King of Diamonds can't
        hand = [Card(Suit.SPADES, Rank.TEN), Card(Suit.SPADES, Rank.NINE),
                Card(Suit.DIAMONDS, Rank.KING)]
        self.assertEqual(self.placed(hand, run=(Suit.SPADES, Rank.FIVE, Rank.EIGHT)),
                         [(Suit.SPADES, Rank.NINE, 1), (Suit.SPADES, Rank.TEN, 1)])

    def test_both_ends_of_a_run_can_grow(self):
        hand = [Card(Suit.SPADES, Rank.THREE), Card(Suit.SPADES, Rank.FOUR),
                Card(Suit.SPADES, Rank.NINE)]
        self.assertEqual(len(self.placed(hand, run=(Suit.SPADES, Rank.FIVE, Rank.EIGHT))), 3)

    def test_a_second_copy_needs_a_second_place_on_a_run(self):
        hand = [Card(Suit.SPADES, Rank.NINE), Card(Suit.SPADES, Rank.NINE)]
        self.assertEqual(self.placed(hand, run=(Suit.SPADES, Rank.FIVE, Rank.EIGHT)),
                         [(Suit.SPADES, Rank.NINE, 1)])

    def test_any_number_of_a_set_rank_can_go_on(self):
        hand = [Card(Suit.SPADES, Rank.NINE), Card(Suit.SPADES, Rank.NINE)]
        self.assertEqual(self.placed(hand, set_rank=Rank.NINE), [(Suit.SPADES, Rank.NINE, 2)])

    def test_a_gap_stops_the_sequence(self):
        hand = [Card(Suit.SPADES, Rank.TEN)]
        self.assertEqual(self.placed(hand, run=(Suit.SPADES, Rank.FIVE, Rank.EIGHT)), [])


class TestObjectiveFirstProbabilisticAgent(unittest.TestCase):
    """ProbabilisticAgent(objective_first=True) chases the objective until it holds it."""

    # A set of 7s, a single 9, and two cards that help nothing: the Ace of Clubs and King of Diamonds
    SEVENS = [Card(Suit.SPADES, Rank.SEVEN), Card(Suit.HEARTS, Rank.SEVEN),
              Card(Suit.DIAMONDS, Rank.SEVEN)]
    HAND = SEVENS + [Card(Suit.SPADES, Rank.NINE), Card(Suit.CLUBS, Rank.ACE),
                     Card(Suit.DIAMONDS, Rank.KING)]

    @staticmethod
    def agent(**kwargs):
        from agents import ProbabilisticAgent
        return ProbabilisticAgent(random_seed=0, objective_first=True, **kwargs)

    def test_discards_the_highest_value_card_that_does_not_help(self):
        ctx = ctx_with_hand(self.HAND)
        action = self.agent().select_action('discard_phase', PlayerView(ctx, 0),
                                            ctx.legal_actions(0, 'discard_phase'))
        self.assertEqual(action, Discard(Suit.CLUBS, Rank.ACE))

    def test_picks_up_a_card_that_builds_towards_the_objective(self):
        # The pair of 9s raises the chance of a second set by about 3% (any rank
        # could still make it), so take it when any gain of 2% is enough
        ctx = ctx_with_hand(self.HAND, discard_top=Card(Suit.HEARTS, Rank.NINE))
        action = self.agent(pickup_ratio=1.02).select_action('pickup_decision', PlayerView(ctx, 0),
                                            [PickStock(), PickDiscard()])
        self.assertEqual(action, PickDiscard())

    def test_draws_from_the_stock_when_the_discard_does_not_help(self):
        ctx = ctx_with_hand(self.HAND, discard_top=Card(Suit.CLUBS, Rank.TWO))
        action = self.agent().select_action('pickup_decision', PlayerView(ctx, 0),
                                            [PickStock(), PickDiscard()])
        self.assertEqual(action, PickStock())

    def test_may_i_threshold_controls_calling(self):
        ctx = ctx_with_hand(self.HAND, discard_top=Card(Suit.HEARTS, Rank.NINE))
        legal = [CallMayI(), Pass()]
        self.assertEqual(self.agent(may_i_ratio=1.0).select_action('may_i_decision', PlayerView(ctx, 0),
                                                                   legal), CallMayI())
        self.assertEqual(self.agent(may_i_ratio=1e9).select_action('may_i_decision', PlayerView(ctx, 0),
                                                                   legal), Pass())

    def test_uses_the_expected_value_logic_once_the_objective_is_held(self):
        from agents import ProbabilisticAgent
        nines = [Card(Suit.SPADES, Rank.NINE), Card(Suit.HEARTS, Rank.NINE),
                 Card(Suit.CLUBS, Rank.NINE)]
        ctx = ctx_with_hand(self.SEVENS + nines + [Card(Suit.CLUBS, Rank.ACE),
                                                        Card(Suit.DIAMONDS, Rank.TWO)])
        legal = ctx.legal_actions(0, 'discard_phase')
        self.assertEqual(self.agent().select_action('discard_phase', PlayerView(ctx, 0), legal),
                         ProbabilisticAgent(random_seed=0).select_action('discard_phase', PlayerView(ctx, 0),
                                                                         legal))



class TestProbabilisticAgentMaths(unittest.TestCase):
    """The ProbabilisticAgent's probability and bookkeeping calculations."""

    def test_cards_an_opponent_laid_are_not_also_counted_as_held(self):
        from agents import ProbabilisticAgent
        ctx = GameContext(num_players=4)
        ctx.deck.clear()
        for p in ctx.players:
            p.hand_list.clear()
            p.private_hand.fill(0)
        opponent = ctx.players[1]
        opponent.receive_cards([Card(Suit.HEARTS, Rank.EIGHT), Card(Suit.CLUBS, Rank.EIGHT)]
                               + [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS,
                                                               Suit.CLUBS)])
        ctx.discard_pile.append(Card(Suit.SPADES, Rank.EIGHT))
        ctx.active_player_idx = 1
        ctx.execute_pickup_discard()  # the opponent picks up 8♠ ...
        ctx.go_down(1, [('set', Rank.EIGHT), ('set', Rank.NINE)])  # ... and lays it

        available = ProbabilisticAgent()._get_available_tensor(PlayerView(ctx, 0),
                                                               ctx.players[0].private_hand, 0)
        self.assertEqual(available[Suit.SPADES, Rank.EIGHT], 1)

    def test_blind_card_value_counts_each_ace_once(self):
        from agents import ProbabilisticAgent
        ctx = GameContext(num_players=4)
        for p in ctx.players:
            p.hand_list.clear()
            p.private_hand.fill(0)
        value = ProbabilisticAgent()._get_expected_stock_value(
            PlayerView(ctx, 0), ctx.players[0].private_hand, 0)
        # Full deck: 8 copies each of 1 Ace (20), 6 low ranks (5), 6 high ranks (10)
        self.assertAlmostEqual(value, 8 * (20 + 6 * 5 + 6 * 10) / 104, places=4)

    def test_down_opponent_threat_follows_their_hand_size(self):
        from agents import ProbabilisticAgent
        ctx = GameContext(num_players=3)
        for p in ctx.players:
            p.hand_list.clear()
            p.private_hand.fill(0)
        put_set(ctx, Rank.SEVEN, (Suit.SPADES, Suit.HEARTS, Suit.CLUBS))
        agent = ProbabilisticAgent(undown_threat=0.0)
        ctx.players[1].is_down = True
        ctx.players[1].receive_cards([Card(Suit.HEARTS, Rank.TWO)])
        view = PlayerView(ctx, 0)
        available = agent._get_available_tensor(view, ctx.players[0].private_hand, 0)
        unknown = float(available[:, :13].sum())
        k = float(available[:, Rank.SEVEN].sum()) / unknown  # only 7s are Key Cards
        one_card = agent._calculate_avalanche_threat(view, 0, available, unknown)
        self.assertAlmostEqual(one_card, 2 * k * (1 - k) + k * k, places=6)

        ctx.players[1].receive_cards([Card(Suit.CLUBS, Rank.THREE)])
        self.assertLess(agent._calculate_avalanche_threat(view, 0, available, unknown),
                        one_card)

    def test_runs_on_the_table_let_a_down_opponent_with_two_cards_go_out(self):
        """With only sets on the table two cards can't both go; a run can unlock them."""
        from agents import ProbabilisticAgent

        def threat(with_run):
            ctx = GameContext(num_players=3)
            for p in ctx.players:
                p.hand_list.clear()
                p.private_hand.fill(0)
            put_set(ctx, Rank.SEVEN, (Suit.SPADES, Suit.HEARTS, Suit.CLUBS))
            if with_run:
                put_run(ctx, Suit.DIAMONDS, Rank.FIVE, Rank.EIGHT)
            ctx.players[1].is_down = True
            ctx.players[1].receive_cards([Card(Suit.HEARTS, Rank.TWO),
                                          Card(Suit.CLUBS, Rank.THREE)])
            ctx.current_round_idx = 1
            agent = ProbabilisticAgent()
            agent._facts = None
            return agent._unlock_threat(PlayerView(ctx, 0), 0, 1, hand_size=2, key_share=0.3)

        self.assertEqual(threat(False), 0)
        self.assertGreater(threat(True), 0)

    def test_deadwood_one_gap_from_a_run_may_be_unlocked_by_others(self):
        """A 10 beyond a run ending at 8 needs someone to place the 9; a King of another suit can't."""
        import numpy as np
        from agents import ProbabilisticAgent
        from tensors import add_card
        ctx = ctx_with_hand([Card(Suit.SPADES, Rank.TEN)], round_idx=1)
        put_run(ctx, Suit.SPADES, Rank.FIVE, Rank.EIGHT)
        view = PlayerView(ctx, 0)
        agent = ProbabilisticAgent()
        agent._facts = None
        ten = np.zeros((4, 14), dtype=np.int8)
        add_card(ten, Suit.SPADES, Rank.TEN)
        king = np.zeros((4, 14), dtype=np.int8)
        add_card(king, Suit.DIAMONDS, Rank.KING)
        self.assertGreater(agent._deadwood_unlocked(view, ten, 1), 0)
        self.assertLess(agent._deadwood_unlocked(view, ten, 1), 1)
        self.assertEqual(agent._deadwood_unlocked(view, king, 1), 0)

    def test_going_out_is_no_likelier_than_completing_the_objective(self):
        from agents import ProbabilisticAgent
        ctx = ctx_with_hand([Card(s, Rank.SEVEN) for s in (Suit.SPADES, Suit.HEARTS,
                                                           Suit.CLUBS)]
                            + [Card(Suit.CLUBS, Rank.KING), Card(Suit.DIAMONDS, Rank.TWO)])
        outlook = ProbabilisticAgent()._outlook(ctx.players[0].private_hand, PlayerView(ctx, 0), 0)
        self.assertLessEqual(outlook['p_out'], outlook['p_win'])

    def test_holding_back_waits_until_it_can_go_out_or_must_go_down(self):
        from types import SimpleNamespace
        agent = HeuristicAgent(random_seed=1, hold_back=1.0, hold_lull=(5, 5),
                               hold_wait=(2, 2), hold_threat=(3, 3))   # holds every round
        left = {'n': 4}
        agent._cards_left_on_going_down = lambda view, idx: left['n']
        me = SimpleNamespace(is_down=False, hand_size=11)
        other = SimpleNamespace(is_down=False, hand_size=11)
        view = SimpleNamespace(current_round_idx=0, current_circuit=3, players=[me, other])
        self.assertTrue(agent._holding_back(view, 0))
        left['n'] = 1                                              # it can go out now
        self.assertFalse(agent._holding_back(view, 0))
        left['n'] = 4
        other.is_down, other.hand_size = True, 3                   # a down player near out
        self.assertFalse(agent._holding_back(view, 0))
        self.assertFalse(agent._holding_back(view, 0))             # and it stays given up
        # A new round draws afresh: with nobody down it waits out its lull...
        other.is_down, other.hand_size = False, 11
        view.current_round_idx = 1
        self.assertTrue(agent._holding_back(view, 0))
        view.current_circuit += 4
        self.assertTrue(agent._holding_back(view, 0))
        view.current_circuit += 1
        self.assertFalse(agent._holding_back(view, 0))
        # ...and once someone is down, its wait counts from then.
        view.current_round_idx = 2
        self.assertTrue(agent._holding_back(view, 0))
        view.current_circuit += 4
        other.is_down = True
        self.assertTrue(agent._holding_back(view, 0))
        view.current_circuit += 1
        self.assertTrue(agent._holding_back(view, 0))
        view.current_circuit += 1
        self.assertFalse(agent._holding_back(view, 0))
        # Without hold_back it never holds back.
        self.assertFalse(HeuristicAgent(random_seed=1)._holding_back(view, 0))

    def test_cards_left_on_going_down_counts_its_own_new_melds(self):
        """Three 7s and three 9s, a fourth 7 and the 10: the 7 goes on its own set, the 10 stays."""
        ctx = ctx_with_hand([Card(s, Rank.SEVEN) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS,
                                                            Suit.DIAMONDS)]
                            + [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS)]
                            + [Card(Suit.CLUBS, Rank.TEN)])
        view = PlayerView(ctx, 0)
        agent = HeuristicAgent(random_seed=1)
        self.assertEqual(agent._cards_left_on_going_down(view, 0), 1)
        self.assertEqual(agent._cards_left_on_going_down(view, 0, (int(Suit.CLUBS), int(Rank.TEN))), 0)
        # Without a 9 the objective is gone.
        self.assertEqual(agent._cards_left_on_going_down(view, 0, (int(Suit.CLUBS), int(Rank.NINE))), 9)
        # An Ace counts at both ends of a run: without it, J-Q-K-A is gone too.
        ctx = ctx_with_hand([Card(Suit.HEARTS, r) for r in (Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE)]
                            + [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS)],
                            round_idx=1)
        view = PlayerView(ctx, 0)
        self.assertEqual(agent._cards_left_on_going_down(view, 0), 0)
        self.assertEqual(agent._cards_left_on_going_down(view, 0, (int(Suit.HEARTS), int(Rank.ACE))), 8)

    def test_with_the_objective_it_discards_towards_going_out(self):
        """It throws the 3 that can't go anywhere, not the fourth King (more points, but it
        goes on its own new set)."""
        ctx = ctx_with_hand([Card(s, Rank.KING) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS,
                                                           Suit.DIAMONDS)]
                            + [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS)]
                            + [Card(Suit.CLUBS, Rank.THREE)])
        view = PlayerView(ctx, 0)
        self.assertEqual(HeuristicAgent(random_seed=1)._choose_discard(view, 0), Discard(Suit.CLUBS, Rank.THREE))

    def test_going_down_counts_cards_for_its_own_new_melds(self):
        """Eight 7s and three 9s: the five 7s beyond its set all go on that set once it is
        down, so it goes down (the old count saw five cards with nowhere to go)."""
        hand = ([Card(s, Rank.SEVEN) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS)] * 2
                + [Card(s, Rank.NINE) for s in (Suit.SPADES, Suit.HEARTS, Suit.CLUBS)])
        ctx = ctx_with_hand(hand)
        view = PlayerView(ctx, 0)
        agent = HeuristicAgent(random_seed=1)
        self.assertEqual(agent._cards_left_on_going_down(view, 0), 0)
        legal = ctx.legal_actions(0, 'go_down_decision')
        if any(isinstance(a, GoDown) for a in legal):
            self.assertIsInstance(agent.select_action('go_down_decision', view, legal), GoDown)

    def test_hold_back_can_be_set_round_by_round(self):
        from types import SimpleNamespace
        agent = HeuristicAgent(random_seed=1, hold_back=(1.0, 0.0))  # [3,3] only
        agent._cards_left_on_going_down = lambda view, idx: 4
        players = [SimpleNamespace(is_down=False, hand_size=11)] * 2
        view = SimpleNamespace(current_round_idx=0, current_circuit=3, players=players)
        self.assertTrue(agent._holding_back(view, 0))
        view.current_round_idx = 1
        self.assertFalse(agent._holding_back(view, 0))
        view.current_round_idx = 5                                   # past the end: 0
        self.assertFalse(agent._holding_back(view, 0))

    def test_an_ace_is_next_to_both_the_two_and_the_king(self):
        from agents import _run_distance
        self.assertEqual(_run_distance(Rank.ACE, Rank.KING), 1)
        self.assertEqual(_run_distance(Rank.ACE, Rank.TWO), 1)
        self.assertEqual(_run_distance(Rank.QUEEN, Rank.ACE), 2)


if __name__ == '__main__':
    unittest.main()

class TestLastOneUp(unittest.TestCase):
    """A Hard player holding the objective while every opponent is down goes down
    within last_up_wait circuits, even when its expected value says wait (a live game
    sat 45 circuits like that: the opponents' last cards could only go on its melds)."""

    def _view(self, circuit, round_idx=1, others_down=True):
        from types import SimpleNamespace
        players = [SimpleNamespace(is_down=False)] + [SimpleNamespace(is_down=others_down)] * 3
        return SimpleNamespace(current_round_idx=round_idx, current_circuit=circuit, players=players)

    def test_it_waits_at_most_last_up_wait_circuits(self):
        from agents import ProbabilisticAgent
        agent = ProbabilisticAgent(random_seed=1)
        self.assertFalse(agent._last_one_up(self._view(29), 0))
        self.assertFalse(agent._last_one_up(self._view(30), 0))
        self.assertFalse(agent._last_one_up(self._view(31), 0))
        self.assertTrue(agent._last_one_up(self._view(32), 0))
        # A new round starts the count again; and it only counts once all are down
        self.assertFalse(agent._last_one_up(self._view(32, round_idx=2), 0))
        self.assertFalse(agent._last_one_up(self._view(90, round_idx=3, others_down=False), 0))

    def test_it_goes_down_though_waiting_looks_better(self):
        from agents import ProbabilisticAgent
        from actions import GoDown
        hand = ([Card(s, Rank.TWO) for s in (Suit.CLUBS, Suit.HEARTS, Suit.DIAMONDS)]
                + [Card(Suit.DIAMONDS, r) for r in (Rank.SIX, Rank.SEVEN, Rank.EIGHT, Rank.NINE)]
                + [Card(Suit.CLUBS, Rank.FOUR), Card(Suit.HEARTS, Rank.NINE)])
        ctx = ctx_with_hand(hand, round_idx=1)
        for p in ctx.players[1:]:
            p.is_down = True
        legal = ctx.legal_actions(0, 'go_down_decision')
        self.assertTrue(any(isinstance(a, GoDown) for a in legal))
        agent = ProbabilisticAgent(random_seed=1)
        agent._best_discard_ev = lambda *args: 1e9          # waiting always looks better
        choices = []
        for circuit in (29, 30, 31, 32):
            ctx.turns_this_round = circuit * ctx.num_players
            choices.append(agent.select_action('go_down_decision', PlayerView(ctx, 0), legal))
        self.assertNotIsInstance(choices[0], GoDown)
        self.assertNotIsInstance(choices[1], GoDown)
        self.assertNotIsInstance(choices[2], GoDown)
        self.assertIsInstance(choices[3], GoDown)


class TestLayoffTiebreak(unittest.TestCase):
    """With layoff_tiebreak, of two discards of one penalty the Easy player keeps the
    one that fits a meld an opponent seems to be building (from their pickups)."""

    def test_it_keeps_a_card_for_an_opponents_set(self):
        ctx = ctx_with_hand([Card(Suit.SPADES, Rank.SEVEN), Card(Suit.CLUBS, Rank.FOUR)])
        add_card(ctx.player_pickup_counts[1], int(Suit.HEARTS), int(Rank.SEVEN))
        view = PlayerView(ctx, 0)
        options = [Card(Suit.SPADES, Rank.SEVEN), Card(Suit.CLUBS, Rank.FOUR)]
        agent = HeuristicAgent(random_seed=1, layoff_tiebreak=True)
        self.assertEqual(agent._keep_layoffs(view, options), [options[1]])
        # Nothing fits: no change; and once that opponent is down, its melds are on the table
        self.assertEqual(agent._keep_layoffs(view, [options[1]]), [options[1]])
        ctx.players[1].is_down = True
        self.assertEqual(agent._keep_layoffs(PlayerView(ctx, 0), options), options)
