"""Direction A: Playability-first Guitar Arrangement, Optimization & Rendering."""

from .arranger import GuitarArrangement, GuitarArranger, GuitarSlice, SectionAdvice
from .fretboard import FretPosition, Fretboard, VoicingCandidate
from .optimizer import CapoEvaluation, GuitarPathOptimizer
from .renderer import GuitarTabRenderer

__all__ = [
    "CapoEvaluation",
    "FretPosition",
    "Fretboard",
    "GuitarArrangement",
    "GuitarArranger",
    "GuitarPathOptimizer",
    "GuitarSlice",
    "GuitarTabRenderer",
    "SectionAdvice",
    "VoicingCandidate",
]
