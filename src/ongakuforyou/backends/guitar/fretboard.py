"""6x24 Guitar Fretboard geometric model & physical playability cost function.

String indexing follows standard TAB convention:
  string 6 = low E  (MIDI 40, index 0 internally)
  string 5 = A      (MIDI 45, index 1)
  string 4 = D      (MIDI 50, index 2)
  string 3 = G      (MIDI 55, index 3)
  string 2 = B      (MIDI 59, index 4)
  string 1 = high E (MIDI 64, index 5)
"""

from __future__ import annotations

from dataclasses import dataclass

STANDARD_TUNING_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)  # String 6 -> String 1


@dataclass(frozen=True)
class FretPosition:
    string: int  # 1 (high E) .. 6 (low E)
    fret: int  # Relative fret above capo (0 = open string)
    midi_pitch: int  # Sounding pitch


@dataclass(frozen=True)
class VoicingCandidate:
    positions: tuple[FretPosition, ...]  # Sorted low string (6) -> high string (1)
    is_barre: bool
    fret_span: int
    centroid_fret: float
    open_strings: int
    emission_cost: float


class Fretboard:
    """Physical geometry & candidate voicing generator for a 6-string guitar."""

    def __init__(
        self,
        tuning: tuple[int, ...] = STANDARD_TUNING_MIDI,
        max_fret: int = 19,
        capo: int = 0,
    ) -> None:
        self.base_tuning = tuning
        self.capo = capo
        self.max_fret = max_fret - capo
        # Effective sounding pitch of open strings with capo attached
        self.open_pitches = tuple(p + capo for p in tuning)

    def string_index_to_number(self, idx: int) -> int:
        return 6 - idx  # idx 0 -> string 6 (low E), idx 5 -> string 1 (high E)

    def candidate_positions_for_pitch(self, midi_pitch: int) -> list[FretPosition]:
        positions: list[FretPosition] = []
        for idx, open_p in enumerate(self.open_pitches):
            fret = midi_pitch - open_p
            if 0 <= fret <= self.max_fret:
                positions.append(
                    FretPosition(
                        string=self.string_index_to_number(idx),
                        fret=fret,
                        midi_pitch=midi_pitch,
                    )
                )
        return positions

    def fold_pitch_to_guitar_range(self, midi_pitch: int) -> tuple[int, int]:
        """Fold out-of-range MIDI pitches by octaves, returning (folded_pitch, octaves_shifted)."""
        low = self.open_pitches[0]
        high = self.open_pitches[-1] + min(12, self.max_fret)
        p = midi_pitch
        shifts = 0
        while p < low:
            p += 12
            shifts += 1
        while p > high:
            p -= 12
            shifts += 1
        return p, shifts

    def generate_voicings(
        self,
        pitches: list[int],
        max_candidates: int = 24,
    ) -> list[VoicingCandidate]:
        """Generate physically playable string/fret assignments for a simultaneous chord/note set."""
        if not pitches:
            return []

        folded_pairs = [self.fold_pitch_to_guitar_range(p) for p in pitches]
        fold_shifts = sum(sh for _, sh in folded_pairs)
        unique_pitches = sorted({p for p, _ in folded_pairs})
        # Limit polyphony to 4 essential voices (keep bass + top melody + inner tones)
        if len(unique_pitches) > 4:
            unique_pitches = [
                unique_pitches[0],
                unique_pitches[1],
                unique_pitches[-2],
                unique_pitches[-1],
            ]

        per_pitch_opts = [self.candidate_positions_for_pitch(p) for p in unique_pitches]
        if any(not opts for opts in per_pitch_opts):
            # Fallback: drop unplayable pitch if capo is too high for a low note
            playable = [
                opts for opts in per_pitch_opts if opts
            ]
            if not playable:
                return []
            per_pitch_opts = playable

        results: list[VoicingCandidate] = []
        used_strings: set[int] = set()
        current: list[FretPosition] = []

        def backtrack(idx: int) -> None:
            if idx == len(per_pitch_opts):
                cand = self._evaluate_voicing(
                    tuple(sorted(current, key=lambda x: -x.string)),
                    octave_fold_count=fold_shifts,
                )
                if cand is not None:
                    results.append(cand)
                return

            for pos in per_pitch_opts[idx]:
                if pos.string in used_strings:
                    continue
                used_strings.add(pos.string)
                current.append(pos)
                backtrack(idx + 1)
                current.pop()
                used_strings.remove(pos.string)

        backtrack(0)

        # If strict rules yield nothing (e.g., dense 4-note cluster), relax to bass + top note
        if not results and len(unique_pitches) > 2:
            return self.generate_voicings([unique_pitches[0], unique_pitches[-1]], max_candidates)

        results.sort(key=lambda c: c.emission_cost)
        return results[:max_candidates]

    def _evaluate_voicing(
        self,
        positions: tuple[FretPosition, ...],
        octave_fold_count: int = 0,
    ) -> VoicingCandidate | None:
        fretted = [p for p in positions if p.fret > 0]
        open_count = len(positions) - len(fretted)
        # Losing original low-end register due to overly high capo hurts tone weight
        fold_penalty = octave_fold_count * 1.65

        if not fretted:
            return VoicingCandidate(
                positions=positions,
                is_barre=False,
                fret_span=0,
                centroid_fret=0.0,
                open_strings=open_count,
                emission_cost=round(0.1 + fold_penalty, 3),
            )

        min_fret = min(p.fret for p in fretted)
        max_fret = max(p.fret for p in fretted)
        span = max_fret - min_fret

        # Hard physical stretch constraint: wider frets near nut require tighter max span
        max_allowed_span = 4 if min_fret <= 4 else 5
        if span > max_allowed_span:
            return None

        # Check finger budget & barre detection
        at_min = [p for p in fretted if p.fret == min_fret]
        is_barre = len(fretted) >= 4 or (len(at_min) >= 2 and len(fretted) >= 3 and open_count == 0)
        fingers_needed = len(fretted) if not is_barre else (1 + len(fretted) - len(at_min))
        if fingers_needed > 4:
            return None

        centroid = sum(p.fret for p in fretted) / len(fretted)

        # Emission cost: reward open strings & comfortable low-mid frets, penalize wide stretches & barres
        cost = fold_penalty
        cost += centroid * 0.35
        cost += span * 0.90
        if span >= 4:
            cost += 1.60
        if is_barre:
            cost += 2.20
        cost -= open_count * 0.65

        # Penalize skipping empty muted interior strings in strummable chords (e.g. string 6 & 2 only)
        if len(positions) >= 2:
            strings_used = [p.string for p in positions]
            string_span = max(strings_used) - min(strings_used) + 1
            interior_gaps = string_span - len(strings_used)
            cost += interior_gaps * 0.35

        return VoicingCandidate(
            positions=positions,
            is_barre=is_barre,
            fret_span=span,
            centroid_fret=round(centroid, 2),
            open_strings=open_count,
            emission_cost=round(max(0.05, cost), 3),
        )

    @staticmethod
    def transition_cost(prev: VoicingCandidate, curr: VoicingCandidate) -> float:
        """Hand movement penalty between two consecutive voicings."""
        # Open-string voicing allows free repositioning
        if prev.centroid_fret == 0.0 or curr.centroid_fret == 0.0:
            return 0.25

        shift = abs(curr.centroid_fret - prev.centroid_fret)
        cost = shift * 0.85
        if shift >= 4.0:
            cost += (shift - 3.0) * 1.1  # Large position jump penalty
        if prev.is_barre and curr.is_barre and shift > 0.5:
            cost += 1.8  # Consecutive shifting barre chords cause rapid hand fatigue
        return round(cost, 3)
