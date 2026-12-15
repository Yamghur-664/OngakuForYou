"""Cross-stem rhythm & harmony guided foundation reconstructor.

Solves the classic "muddy rock/metal mix" problem: when distorted guitars and
loud drums mask bass & low-end harmony, acoustic AMT outputs low-confidence
ghost notes and octave jumps. This module detects muddy bars and reconstructs
clean bass / rhythm foundations using:
  1. High-confidence drum transients (especially Kick hits)
  2. Macro chord progression roots & fifths
  3. Section energy & groove templates (kick_locked / driving_8th / sustained)
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ongakuforyou.ir import ChordSpan, DrumHit, MusicIR, NoteEvent, Section, Track


@dataclass
class ReconstructionConfig:
    """Thresholds controlling when rhythm-prior reconstruction takes over."""

    confidence_threshold: float = 0.58
    distortion_threshold: float = 0.55
    quantize_step_beats: float = 0.25  # 16th-note grid
    bass_min_midi: int = 28  # E1
    bass_max_midi: int = 52  # E3
    rhythm_guitar_min_midi: int = 40  # E2


def _nearest_midi_for_pc(pc: int, low: int, high: int) -> int:
    candidates = [m for m in range(low, high + 1) if m % 12 == pc % 12]
    if not candidates:
        return low + ((pc - low) % 12)
    return candidates[0]


def _quantize(beat: float, step: float) -> float:
    return round(beat / step) * step


class RhythmFoundationReconstructor:
    """Hybrid Neuro-Symbolic reconstructor for muddy bass & rhythm-guitar bars."""

    def __init__(self, config: ReconstructionConfig | None = None) -> None:
        self.config = config or ReconstructionConfig()

    def reconstruct(self, ir: MusicIR) -> MusicIR:
        out = deepcopy(ir)
        bpb = out.meta.beats_per_bar
        total_bars = out.total_bars()

        bass_track = out.get_track_by_role("bass")
        if bass_track is None:
            bass_track = Track(name="Bass (Reconstructed)", role="bass", gm_program=34)
            out.tracks.append(bass_track)

        rhythm_track = out.get_track_by_role("rhythm_guitar")
        if rhythm_track is None:
            rhythm_track = Track(
                name="Rhythm Guitar (Power/Chords)",
                role="rhythm_guitar",
                gm_program=30,
            )
            out.tracks.append(rhythm_track)

        clean_bass_notes: list[NoteEvent] = []
        clean_rhythm_notes: list[NoteEvent] = []
        logs: list[str] = list(out.reconstruction_log)

        for bar in range(1, total_bars + 1):
            bar_start = (bar - 1) * bpb
            bar_end = bar * bpb
            section = out.get_section_for_bar(bar) or Section(
                name="Main", start_bar=1, end_bar=total_bars
            )

            bar_bass = [n for n in bass_track.notes if bar_start - 1e-6 <= n.start_beat < bar_end - 1e-6]
            bar_rhythm = [n for n in rhythm_track.notes if bar_start - 1e-6 <= n.start_beat < bar_end - 1e-6]
            bar_kicks = [
                d for d in out.drum_hits
                if d.drum_type == "kick" and bar_start - 1e-6 <= d.beat < bar_end - 1e-6
            ]

            avg_conf = (
                sum(n.confidence for n in bar_bass) / len(bar_bass)
                if bar_bass
                else 0.0
            )
            is_muddy = (
                not bar_bass
                or avg_conf < self.config.confidence_threshold
                or section.distortion_level >= self.config.distortion_threshold
            )

            if not is_muddy:
                # High-confidence bar: preserve real performance and gently quantize
                for n in bar_bass:
                    clean_bass_notes.append(self._quantize_note(n))
                for n in bar_rhythm:
                    clean_rhythm_notes.append(self._quantize_note(n))
                logs.append(
                    f"Bar {bar:02d} [{section.name}]: 声学直扒保留 (avg_conf={avg_conf:.2f})"
                )
            else:
                groove = self._choose_groove(section, bar_kicks)
                rebuilt_bass, rebuilt_rhythm = self._synthesize_bar_foundation(
                    ir=out,
                    bar_start=bar_start,
                    bar_end=bar_end,
                    section=section,
                    kicks=bar_kicks,
                    groove=groove,
                )
                clean_bass_notes.extend(rebuilt_bass)
                clean_rhythm_notes.extend(rebuilt_rhythm)
                logs.append(
                    f"Bar {bar:02d} [{section.name}]: 检测到低频混叠 (avg_conf={avg_conf:.2f}, "
                    f"distortion={section.distortion_level:.2f}) -> 启用 [{groove}] 节奏型+和弦根音推算重建"
                )

        bass_track.notes = sorted(clean_bass_notes, key=lambda n: (n.start_beat, n.pitch))
        rhythm_track.notes = sorted(clean_rhythm_notes, key=lambda n: (n.start_beat, n.pitch))
        out.reconstruction_log = logs
        return out

    def _quantize_note(self, note: NoteEvent) -> NoteEvent:
        step = self.config.quantize_step_beats
        start = _quantize(note.start_beat, step)
        dur = max(step, _quantize(note.duration_beats, step))
        return NoteEvent(
            pitch=note.pitch,
            start_beat=start,
            duration_beats=dur,
            velocity=note.velocity,
            confidence=note.confidence,
            source=note.source,
            articulation=note.articulation,
        )

    def _choose_groove(self, section: Section, kicks: list[DrumHit]) -> str:
        if section.groove_hint != "auto":
            return section.groove_hint
        if section.energy >= 0.72:
            return "driving_8th"
        if len(kicks) >= 3 and section.energy >= 0.45:
            return "kick_locked"
        if section.energy < 0.35:
            return "sustained"
        return "kick_locked"

    def _synthesize_bar_foundation(
        self,
        ir: MusicIR,
        bar_start: float,
        bar_end: float,
        section: Section,
        kicks: list[DrumHit],
        groove: str,
    ) -> tuple[list[NoteEvent], list[NoteEvent]]:
        bass_notes: list[NoteEvent] = []
        rhythm_notes: list[NoteEvent] = []

        kick_beats = sorted({_quantize(k.beat, 0.25) for k in kicks})

        if groove == "driving_8th":
            # Classic rock / J-Rock 8th-note root chug with kick accents & palm-mutes
            step = 0.5
            cursor = bar_start
            while cursor < bar_end - 1e-6:
                chord = ir.get_chord_at_beat(cursor)
                if chord is not None:
                    is_kick = any(abs(cursor - kb) < 0.15 for kb in kick_beats)
                    is_downbeat = abs((cursor - bar_start) % 2.0) < 1e-6
                    accent = is_kick or is_downbeat
                    bass_pitch = _nearest_midi_for_pc(
                        chord.effective_bass_pc,
                        self.config.bass_min_midi,
                        self.config.bass_max_midi,
                    )
                    bass_notes.append(
                        NoteEvent(
                            pitch=bass_pitch,
                            start_beat=cursor,
                            duration_beats=0.45,
                            velocity=108 if accent else 86,
                            confidence=0.90,
                            source="reconstructed",
                            articulation="accent" if accent else "normal",
                        )
                    )
                    # Rhythm guitar power chord (root + 5th) on driving 8ths
                    g_root = _nearest_midi_for_pc(
                        chord.root_pc,
                        self.config.rhythm_guitar_min_midi,
                        self.config.rhythm_guitar_min_midi + 11,
                    )
                    art = "power_chord" if accent else "palm_mute"
                    vel = 104 if accent else 78
                    for interval in (0, 7):
                        rhythm_notes.append(
                            NoteEvent(
                                pitch=g_root + interval,
                                start_beat=cursor,
                                duration_beats=0.45 if accent else 0.30,
                                velocity=vel,
                                confidence=0.88,
                                source="reconstructed",
                                articulation=art,
                            )
                        )
                cursor += step

        elif groove == "kick_locked":
            # Lock bass and power-chord hits directly to detected kick drum transients
            onsets = kick_beats if kick_beats else [bar_start, bar_start + 2.0]
            for idx, onset in enumerate(onsets):
                next_beat = onsets[idx + 1] if idx + 1 < len(onsets) else bar_end
                dur = max(0.25, min(1.5, next_beat - onset))
                chord = ir.get_chord_at_beat(onset)
                if chord is None:
                    continue
                bass_pitch = _nearest_midi_for_pc(
                    chord.effective_bass_pc,
                    self.config.bass_min_midi,
                    self.config.bass_max_midi,
                )
                bass_notes.append(
                    NoteEvent(
                        pitch=bass_pitch,
                        start_beat=onset,
                        duration_beats=dur * 0.9,
                        velocity=102,
                        confidence=0.92,
                        source="reconstructed",
                        articulation="accent",
                    )
                )
                g_root = _nearest_midi_for_pc(
                    chord.root_pc,
                    self.config.rhythm_guitar_min_midi,
                    self.config.rhythm_guitar_min_midi + 11,
                )
                for interval in (0, 7, 12):
                    rhythm_notes.append(
                        NoteEvent(
                            pitch=g_root + interval,
                            start_beat=onset,
                            duration_beats=dur * 0.85,
                            velocity=95,
                            confidence=0.88,
                            source="reconstructed",
                            articulation="power_chord",
                        )
                    )

        else:
            # Sustained / arpeggio low-energy foundation aligned to chord spans in this bar
            bar_chords = [
                c for c in ir.chords
                if c.end_beat > bar_start + 1e-6 and c.start_beat < bar_end - 1e-6
            ]
            if not bar_chords:
                fallback = ir.get_chord_at_beat(bar_start)
                bar_chords = [fallback] if fallback else []

            for chord in bar_chords:
                seg_start = max(bar_start, chord.start_beat)
                seg_end = min(bar_end, chord.end_beat)
                seg_dur = max(0.5, seg_end - seg_start)
                bass_pitch = _nearest_midi_for_pc(
                    chord.effective_bass_pc,
                    self.config.bass_min_midi,
                    self.config.bass_max_midi,
                )
                bass_notes.append(
                    NoteEvent(
                        pitch=bass_pitch,
                        start_beat=seg_start,
                        duration_beats=seg_dur,
                        velocity=80,
                        confidence=0.85,
                        source="reconstructed",
                        articulation="normal",
                    )
                )
                rhythm_notes.extend(self._make_arpeggio(chord, seg_start, seg_end))

        return bass_notes, rhythm_notes

    def _make_arpeggio(self, chord: ChordSpan, start: float, end: float) -> list[NoteEvent]:
        root = _nearest_midi_for_pc(
            chord.root_pc,
            self.config.rhythm_guitar_min_midi,
            self.config.rhythm_guitar_min_midi + 11,
        )
        intervals = chord.chord_intervals()
        pattern = [root + intervals[0], root + intervals[-1], root + 12, root + intervals[1] + 12]
        notes: list[NoteEvent] = []
        cursor = start
        idx = 0
        while cursor < end - 1e-6:
            notes.append(
                NoteEvent(
                    pitch=pattern[idx % len(pattern)],
                    start_beat=cursor,
                    duration_beats=0.5,
                    velocity=74,
                    confidence=0.85,
                    source="reconstructed",
                    articulation="normal",
                )
            )
            cursor += 0.5
            idx += 1
        return notes
