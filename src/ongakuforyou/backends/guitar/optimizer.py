"""Viterbi Dynamic Programming optimizer & Global Capo search for guitar playability."""

from __future__ import annotations

from dataclasses import dataclass

from ongakuforyou.backends.guitar.fretboard import Fretboard, VoicingCandidate


@dataclass
class CapoEvaluation:
    capo: int
    total_cost: float
    avg_cost_per_slice: float
    barre_count: int
    open_string_ratio: float
    avg_fret: float
    max_position_jump: float


class GuitarPathOptimizer:
    """Finds the globally most playable fretboard path & optimal capo position."""

    def solve_viterbi(
        self,
        pitch_slices: list[list[int]],
        capo: int = 0,
    ) -> tuple[list[VoicingCandidate], CapoEvaluation]:
        board = Fretboard(capo=capo)
        layers: list[list[VoicingCandidate]] = []

        for pitches in pitch_slices:
            cands = board.generate_voicings(pitches)
            if not cands:
                # Last-resort single folded root note
                fallback_pitch, _ = board.fold_pitch_to_guitar_range(pitches[0])
                cands = board.generate_voicings([fallback_pitch])
            layers.append(cands)

        if not layers:
            empty_eval = CapoEvaluation(
                capo=capo,
                total_cost=0.0,
                avg_cost_per_slice=0.0,
                barre_count=0,
                open_string_ratio=0.0,
                avg_fret=0.0,
                max_position_jump=0.0,
            )
            return [], empty_eval

        # Viterbi DP tables
        dp: list[list[float]] = [[c.emission_cost for c in layers[0]]]
        backptr: list[list[int]] = [[-1 for _ in layers[0]]]

        for t in range(1, len(layers)):
            prev_layer = layers[t - 1]
            curr_layer = layers[t]
            curr_dp: list[float] = []
            curr_bp: list[int] = []

            for c_curr in curr_layer:
                best_cost = float("inf")
                best_prev = 0
                for j, c_prev in enumerate(prev_layer):
                    cand_cost = dp[t - 1][j] + board.transition_cost(c_prev, c_curr) + c_curr.emission_cost
                    if cand_cost < best_cost:
                        best_cost = cand_cost
                        best_prev = j
                curr_dp.append(best_cost)
                curr_bp.append(best_prev)

            dp.append(curr_dp)
            backptr.append(curr_bp)

        # Backtrack optimal path
        last_idx = min(range(len(dp[-1])), key=lambda i: dp[-1][i])
        total_cost = dp[-1][last_idx]
        chosen: list[VoicingCandidate] = [layers[-1][last_idx]]
        idx = last_idx
        for t in range(len(layers) - 1, 0, -1):
            idx = backptr[t][idx]
            chosen.append(layers[t - 1][idx])
        chosen.reverse()

        # Summary ergonomics metrics
        barre_count = sum(1 for c in chosen if c.is_barre)
        total_notes = sum(len(c.positions) for c in chosen)
        total_open = sum(c.open_strings for c in chosen)
        avg_fret = sum(c.centroid_fret for c in chosen) / max(1, len(chosen))
        max_jump = 0.0
        for a, b in zip(chosen, chosen[1:]):
            if a.centroid_fret > 0 and b.centroid_fret > 0:
                max_jump = max(max_jump, abs(b.centroid_fret - a.centroid_fret))

        evaluation = CapoEvaluation(
            capo=capo,
            total_cost=round(total_cost, 2),
            avg_cost_per_slice=round(total_cost / max(1, len(chosen)), 3),
            barre_count=barre_count,
            open_string_ratio=round(total_open / max(1, total_notes), 3),
            avg_fret=round(avg_fret, 2),
            max_position_jump=round(max_jump, 2),
        )
        return chosen, evaluation

    def find_optimal_capo(
        self,
        pitch_slices: list[list[int]],
        capo_range: range = range(0, 8),
    ) -> tuple[int, list[VoicingCandidate], list[CapoEvaluation]]:
        """Evaluate every candidate capo and choose the most comfortable global solution."""
        evaluations: list[CapoEvaluation] = []
        best_capo = 0
        best_path: list[VoicingCandidate] = []
        best_score = float("inf")

        for capo in capo_range:
            path, ev = self.solve_viterbi(pitch_slices, capo=capo)
            # Small preference against very high capo (fret 6-7 narrows spacing) unless clearly better
            adjusted_score = ev.total_cost + capo * 0.35
            evaluations.append(ev)
            if adjusted_score < best_score:
                best_score = adjusted_score
                best_capo = capo
                best_path = path

        evaluations.sort(key=lambda e: e.total_cost)
        return best_capo, best_path, evaluations
