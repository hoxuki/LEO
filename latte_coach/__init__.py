"""LEO (Latte Art Coach) — CV grading engine, coaching feedback, pour
library, pour reverse-engineering, gamified journey, the video pour coach,
and the spout trainer. Fully offline."""
__version__ = "2.6.0"

from latte_coach.coach import LatteArtCoach
from latte_coach.feedback import (
    rule_based_feedback,
    wbc_grade,
    FEEDBACK_KEYS,
)
from latte_coach.reverse import compose_walkthrough, reverse_engineer
from latte_coach.patterns import (
    PATTERNS,
    DISPLAY_LABELS,
    canonical_pattern,
)
from latte_coach.tutorials import (
    TUTORIALS,
    MILK_PREP,
    TUTORIAL_TRIGGER_SCORE,
    get_tutorial,
    search_tutorials,
)
from latte_coach.video import PourVideoCoach, VIDEO_DESIGNS
from latte_coach.spout import SpoutTracker, SpoutTrainer, choreograph

__all__ = [
    "LatteArtCoach",
    "PourVideoCoach",
    "VIDEO_DESIGNS",
    "SpoutTracker",
    "SpoutTrainer",
    "choreograph",
    "compose_walkthrough",
    "reverse_engineer",
    "rule_based_feedback",
    "wbc_grade",
    "FEEDBACK_KEYS",
    "PATTERNS",
    "DISPLAY_LABELS",
    "canonical_pattern",
    "TUTORIALS",
    "MILK_PREP",
    "TUTORIAL_TRIGGER_SCORE",
    "get_tutorial",
    "search_tutorials",
]
