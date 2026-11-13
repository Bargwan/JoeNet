"""
Helpers for card-count tensors: 4 suits x 14 columns, where column 0 is the Ace
(low), 1 is the Two, ..., 12 is the King and 13 is the Ace again (high). An Ace
is counted in both column 0 and column 13, so runs can use it at either end.
"""

COUNT_CAP = 10


def add_card(tensor, suit, rank):
    """Adds one copy of a card (rank 0-13), keeping an Ace's two columns in step."""
    _change(tensor, suit, rank, 1)


def remove_card(tensor, suit, rank):
    """Removes one copy of a card (rank 0-13), keeping an Ace's two columns in step."""
    _change(tensor, suit, rank, -1)


def _change(tensor, suit, rank, delta):
    # Counts stay between 0 and COUNT_CAP (an unsigned tensor would otherwise wrap round).
    for column in (0, 13) if rank in (0, 13) else (rank,):
        tensor[suit, column] = min(max(int(tensor[suit, column]) + delta, 0), COUNT_CAP)


def faces(tensor):
    """Yields (suit, rank, count) for every card held, ranks 0-12 (each Ace once)."""
    for suit in range(4):
        for rank in range(13):
            count = int(tensor[suit, rank])
            if count:
                yield suit, rank, count
