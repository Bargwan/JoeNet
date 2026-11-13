"""
The Joe turn flow as a python-statemachine state machine: the readable reference
version. fast_engine.py implements the same flow by hand for speed; the parity
tests keep them in step. Run this module to draw the state diagram.
"""
import logging

from statemachine import State, StateMachine

from actions import CallMayI, GoDown, Pass, PickDiscard, PickStock, Wait
from engine_driver import EngineDriver

logger = logging.getLogger(__name__)


class JoeEngine(EngineDriver, StateMachine):
    """
    State machine for one game of Joe, organised in the order a turn happens.
    The rules themselves are applied by the GameContext passed in. Drive it with
    advance(), decider() and apply(action) from EngineDriver.
    """

    def __init__(self, context):
        self.ctx = context
        super().__init__()

    @property
    def state_id(self) -> str:
        """
        Universal normalizer. Guarantees the engine always reports its
        current state as a standard snake_case string, regardless of
        the underlying python-statemachine version or human-readable name.
        """
        return self.current_state.name.lower().replace(' ', '_').replace('-', '_')

    # ========================================================================
    # 1. STATES
    # ========================================================================

    # --- Phase: Initialization ---
    setup = State('Setup', initial=True)
    dealing = State('Dealing')

    # --- Phase: Turn Start & Pickup ---
    start_turn = State('Start Turn')
    pickup_decision = State('Pickup Decision')  # WAITING STATE
    processing_pickup = State('Processing Pickup')  # AUTOMATIC

    # --- Phase: May-I Sub-Loop ---
    may_i_check = State('May-I Check')  # AUTOMATIC
    may_i_decision = State('May-I Decision')  # WAITING STATE

    # --- Phase: Hand Evaluation & Going Down ---
    go_down_decision = State('Go Down Decision')  # WAITING STATE
    going_down = State('Going Down')  # AUTOMATIC

    # --- Phase: Table Play ---
    table_play_phase = State('Table Play Phase')  # WAITING STATE
    processing_table_play = State('Processing Table Play')  # AUTOMATIC

    # --- Phase: Discard ---
    discard_phase = State('Discard Phase')  # WAITING STATE
    processing_discard = State('Processing Discard')  # AUTOMATIC

    # --- Phase: Resolution ---
    round_end = State('Round End')  # AUTOMATIC
    game_over = State('Game Over', final=True)

    # ========================================================================
    # 2. TRANSITIONS
    # ========================================================================

    # --- Phase: Initialization ---
    start_game = setup.to(dealing)
    deal_cards = dealing.to(start_turn)

    # --- Phase: Turn Start & Pickup ---
    enter_pickup = start_turn.to(pickup_decision)
    resolve_pickup = (
            pickup_decision.to(processing_pickup, cond="action_is_discard")
            | pickup_decision.to(may_i_check, cond="action_is_stock")
    )

    # --- Phase: May-I Sub-Loop ---
    evaluate_may_i_target = (
            may_i_check.to(processing_pickup, cond="all_targets_checked")
            | may_i_check.to(may_i_decision, cond="target_is_eligible")
    )
    skip_ineligible_target = may_i_check.to(may_i_check, cond="target_is_ineligible")
    resolve_may_i = (
            may_i_decision.to(processing_pickup, cond="action_is_call")
            | may_i_decision.to(may_i_check, cond="action_is_pass")
    )

    # --- Phase: Hand Evaluation & Going Down ---
    evaluate_hand = (
            processing_pickup.to(table_play_phase, cond="is_already_down")
            | processing_pickup.to(discard_phase, cond="cannot_go_down")
            | processing_pickup.to(go_down_decision, cond="can_go_down_valid")
    )
    resolve_go_down = (
            go_down_decision.to(going_down, cond="action_is_go_down")
            | go_down_decision.to(discard_phase, cond="action_is_wait")
    )
    commit_melds = (
            going_down.to(round_end, cond="hand_is_empty")
            | going_down.to(round_end, cond="stalemate_reached")
            | going_down.to(table_play_phase)
    )

    # --- Phase: Table Play ---
    perform_table_play = table_play_phase.to(processing_table_play)
    evaluate_table_play = (
            processing_table_play.to(round_end, cond="hand_is_empty")
            | processing_table_play.to(round_end, cond="stalemate_reached")
            | processing_table_play.to(table_play_phase)
    )
    # A player whose hand empties goes out at once (above), so table play only
    # ever ends with cards left to discard.
    end_table_play = table_play_phase.to(discard_phase)

    # --- Phase: Discard ---
    perform_discard = discard_phase.to(processing_discard)
    evaluate_discard_result = (
            processing_discard.to(round_end, cond="hand_is_empty")
            | processing_discard.to(round_end, cond="round_cap_reached")
            | processing_discard.to(start_turn, cond="hand_not_empty")
    )

    # --- Phase: Resolution ---
    resolve_round_end = (
            round_end.to(game_over, cond="is_tournament_over")
            | round_end.to(dealing)
    )

    # ========================================================================
    # 3. GUARDS (Conditionals)
    # ========================================================================

    def action_is_stock(self, action):
        return isinstance(action, PickStock)

    def action_is_discard(self, action):
        return isinstance(action, PickDiscard)

    def action_is_call(self, action):
        return isinstance(action, CallMayI)

    def action_is_pass(self, action):
        return isinstance(action, Pass)

    def action_is_go_down(self, action):
        return isinstance(action, GoDown)

    def action_is_wait(self, action):
        return isinstance(action, Wait)

    def is_already_down(self):
        return self.ctx.active_player.is_down

    def cannot_go_down(self):
        return not self.ctx.active_player.is_down and not self.ctx.check_hand_objective(
            self.ctx.active_player_idx)

    def can_go_down_valid(self):
        return not self.ctx.active_player.is_down and self.ctx.check_hand_objective(
            self.ctx.active_player_idx)

    def all_targets_checked(self):
        return self.ctx.all_may_i_targets_checked()

    def target_is_eligible(self):
        return self.ctx.is_may_i_target_eligible()

    def target_is_ineligible(self):
        return not self.ctx.is_may_i_target_eligible()

    def hand_is_empty(self):
        return len(self.ctx.active_player.hand_list) == 0

    def hand_not_empty(self):
        return not self.hand_is_empty()

    def is_tournament_over(self):
        return self.ctx.current_round_idx >= self.ctx.config.num_rounds

    def round_cap_reached(self):
        return self.ctx.round_cap_reached()

    def stalemate_reached(self):
        # Checked after hand_is_empty: a player with no cards left has gone out instead.
        return bool(self.ctx.active_player.hand_list) and self.ctx.is_stalemate()

    # ========================================================================
    # 4. CALLBACKS (Action Hooks)
    # ========================================================================

    def on_enter_dealing(self):
        if self.ctx.current_round_idx == 0:
            self.ctx.choose_first_dealer()
        else:
            self.ctx.rotate_dealer()
        self.ctx.execute_deal()

    def on_enter_start_turn(self):
        self.ctx.rotate_player()
        self.ctx.count_turn()
        logger.debug(
            f"--- START TURN: Player {self.ctx.active_player_idx} (Circuit {self.ctx.current_circuit}, Turn {self.ctx.turns_this_round}) ---")

    def before_resolve_pickup(self, action):
        if isinstance(action, PickDiscard):
            self.ctx.execute_pickup_discard()
        elif isinstance(action, PickStock):
            self.ctx.choose_stock()

    def on_enter_processing_pickup(self):
        self.ctx.draw_pending_stock_card()  # after any May-I (rules.md Section 5)
        self.evaluate_hand()

    def on_enter_may_i_check(self):
        if self.all_targets_checked() or self.target_is_eligible():
            self.evaluate_may_i_target()
        else:
            self.skip_ineligible_target()

    def before_skip_ineligible_target(self):
        self.ctx.advance_may_i_target()

    def before_resolve_may_i(self, action):
        if isinstance(action, Pass):
            self.ctx.advance_may_i_target()
        elif isinstance(action, CallMayI):
            self.ctx.execute_may_i_call()

    def before_resolve_go_down(self, action):
        # Lay the chosen melds first: an invalid choice raises before the state changes.
        if isinstance(action, GoDown):
            self.ctx.go_down(self.ctx.active_player_idx, list(action.melds))

    def on_enter_going_down(self):
        self.commit_melds()

    def on_enter_processing_table_play(self, card_index: int, destination: int):
        self.ctx.execute_table_play(self.ctx.active_player_idx, card_index, destination)
        self.evaluate_table_play()

    def on_enter_processing_discard(self, card_index: int):
        self.ctx.execute_discard(self.ctx.active_player_idx, card_index)
        self.evaluate_discard_result()

    def on_enter_round_end(self):
        self.ctx.calculate_scores()
        self.resolve_round_end()


def generate_diagram():
    """Saves the state diagram as joe_engine_flow.png (needs Graphviz)."""
    from statemachine.contrib.diagram import DotGraphMachine
    graph = DotGraphMachine(JoeEngine)
    dot = graph()
    dot.set_rankdir("TB")
    dot.set_dpi(300)
    dot.write_png("joe_engine_flow.png")
    print("Graph successfully generated and saved as 'joe_engine_flow.png'")


if __name__ == '__main__':
    generate_diagram()