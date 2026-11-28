from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

_MAJOR_TO_CAMELOT: dict[int, int] = {
    0: 8,
    1: 3,
    2: 10,
    3: 5,
    4: 12,
    5: 7,
    6: 2,
    7: 9,
    8: 4,
    9: 11,
    10: 6,
    11: 1,
}

_MINOR_TO_CAMELOT: dict[int, int] = {
    0: 5,
    1: 12,
    2: 7,
    3: 2,
    4: 9,
    5: 4,
    6: 11,
    7: 6,
    8: 1,
    9: 8,
    10: 3,
    11: 10,
}


@dataclass(frozen=True, slots=True)
class CamelotKey:
    number: int
    letter: Literal["A", "B"]

    @property
    def code(self) -> str:
        return f"{self.number}{self.letter}"


def to_camelot(key: Optional[int], mode: Optional[int]) -> Optional[CamelotKey]:
    if key is None or mode is None:
        return None
    if key < 0 or key > 11 or mode not in (0, 1):
        return None

    if mode == 1:
        return CamelotKey(number=_MAJOR_TO_CAMELOT[key], letter="B")
    return CamelotKey(number=_MINOR_TO_CAMELOT[key], letter="A")


def compatible_camelot_keys(anchor: CamelotKey) -> set[CamelotKey]:
    prev_num = ((anchor.number - 2) % 12) + 1
    next_num = (anchor.number % 12) + 1
    rel_letter: Literal["A", "B"] = "B" if anchor.letter == "A" else "A"
    return {
        CamelotKey(number=anchor.number, letter=anchor.letter),
        CamelotKey(number=prev_num, letter=anchor.letter),
        CamelotKey(number=next_num, letter=anchor.letter),
        CamelotKey(number=anchor.number, letter=rel_letter),
    }


def camelot_distance(a: CamelotKey, b: CamelotKey) -> int:
    raw_diff = abs(a.number - b.number)
    step_dist = min(raw_diff, 12 - raw_diff)
    mode_penalty = 0 if a.letter == b.letter else 1
    return step_dist + mode_penalty
