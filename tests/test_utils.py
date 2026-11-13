import numpy as np

from cards import Card
from game_context import GameContext, TableRun, TableSet
from tensors import add_card


def _new_card(ctx, suit, rank):
    """A card object for a table built in a test (second copy if the first is already used)."""
    used = {c.id for m in ctx.sets_on_table + ctx.runs_on_table for c in m.cards}
    first = Card(suit, rank, 0)
    return first if first.id not in used else Card(suit, rank, 1)


def put_set(ctx, rank, suits, owner=None):
    """Lays a set of `rank` on the table, one card per entry in `suits`."""
    cards = [_new_card(ctx, suit, rank) for suit in suits]
    for card in cards:
        add_card(ctx.table_sets, card.suit, card.rank)
    ctx.sets_on_table.append(TableSet(rank, cards, owner))


def add_to_set(ctx, rank, suit):
    """Adds one card to the first set of `rank` on the table."""
    card = _new_card(ctx, suit, rank)
    next(s for s in ctx.sets_on_table if s.rank == rank).cards.append(card)
    add_card(ctx.table_sets, card.suit, card.rank)


def put_run(ctx, suit, low, high, owner=None):
    """Lays a run of `suit` on the table from position `low` to `high` (0 and 13 are Aces)."""
    cards = [_new_card(ctx, suit, pos % 13) for pos in range(low, high + 1)]
    for card in cards:
        add_card(ctx.table_runs, card.suit, card.rank)
    ctx.runs_on_table.append(TableRun(suit, low, high, cards, owner))


def ctx_with_hand(cards, round_idx=0, discard_top=None, num_players=4):
    """A fresh game in round `round_idx` where player 0 holds exactly `cards`."""
    ctx = GameContext(num_players=num_players)
    ctx.current_round_idx = round_idx
    player = ctx.players[0]
    player.hand_list.clear()
    player.private_hand.fill(0)
    player.receive_cards(cards)
    if discard_top is not None:
        ctx.discard_pile.append(discard_top)
    return ctx


def verify_mass_integrity(test_case, ctx, expected_total=None):
    """
    Shared helper to mathematically prove that no cards have been created,
    destroyed, or desynchronized between Python lists and NumPy tensors.
    """
    total_cards = 0

    # 1. Deck
    total_cards += len(ctx.deck)

    # 2. Discard Pile & Dead Cards Sync
    total_cards += len(ctx.discard_pile)

    # dead_cards holds every discard except the top card, when the top can still be taken
    top_available = bool(ctx.discard_pile) and getattr(ctx, 'top_discard_available', True)
    expected_dead = len(ctx.discard_pile) - (1 if top_available else 0)
    actual_dead = np.sum(ctx.dead_cards[:, 0:13])
    test_case.assertEqual(
        expected_dead, actual_dead,
        f"Discard Sync Error: List has {len(ctx.discard_pile)}, dead_cards has {actual_dead}."
    )

    # 3. Player Hands Sync
    for i, player in enumerate(ctx.players):
        list_count = len(player.hand_list)
        tensor_count = np.sum(player.private_hand[:, 0:13])

        test_case.assertEqual(
            list_count, tensor_count,
            f"Player {i} Sync Error: List={list_count}, Tensor={tensor_count}."
        )
        total_cards += list_count

    # 4. Table Tensors
    table_set_count = np.sum(ctx.table_sets[:, 0:13])
    table_run_count = np.sum(ctx.table_runs[:, 0:13])
    total_cards += (table_set_count + table_run_count)

    # 5. Global Total Assertion
    if expected_total is not None:
        test_case.assertEqual(
            total_cards, expected_total,
            f"Mass Conservation Error: Expected {expected_total}, found {total_cards}."
        )

    return total_cards

def check_meld_records(ctx):
    """The meld records on the table hold exactly the cards the table counts say."""
    import numpy as np
    for records, counts in ((ctx.sets_on_table, ctx.table_sets),
                            (ctx.runs_on_table, ctx.table_runs)):
        from_records = np.zeros((4, 14), dtype=np.int64)
        for meld in records:
            for card in meld.cards:
                add_card(from_records, card.suit, card.rank)
        assert (from_records[:, :13] == counts[:, :13]).all(), "meld records out of step"
    for run in ctx.runs_on_table:
        positions = [run.low + i for i in range(len(run.cards))]
        assert positions[-1] == run.high, "run cards don't span its ends"
        assert [int(c.rank) for c in run.cards] == [p % 13 for p in positions]
