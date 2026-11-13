from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class JoeConfig:
    """
    Holds penalty point values and global game settings.
    Injected into GameContext to decouple scoring math from core logic.
    """
    points_ace: int = 20
    points_eight_to_king: int = 10
    points_two_to_seven: int = 5

    # Engine safety net (not a rule): a round is ended and scored normally after this many
    # full circuits of the table. ~15 circuits of 4 players exhaust the 59-card stock once.
    max_turns: int = 100

    # May-Is each player may call per round (rules.md Section 5)
    max_may_is: int = 3

    # Round Index -> (Sets Needed, Runs Needed)
    objective_map: Dict[int, Tuple[int, int]] = field(default_factory=lambda: {
        0: (2, 0),  # [3,3]
        1: (1, 1),  # [3,4]
        2: (0, 2),  # [4,4]
        3: (3, 0),  # [3,3,3]
        4: (2, 1),  # [3,3,4]
        5: (1, 2),  # [3,4,4]
        6: (0, 3),  # [4,4,4]
    })

    @property
    def num_rounds(self) -> int:
        """Game Rounds in a game: one per objective."""
        return len(self.objective_map)

    def card_penalty(self, rank: int) -> int:
        """Penalty points for one card (rank 0-12, or 13 for a high Ace): rules.md Section 9."""
        rank %= 13
        if rank == 0:
            return self.points_ace
        if rank >= 7:  # 8 through King
            return self.points_eight_to_king
        return self.points_two_to_seven  # 2 through 7