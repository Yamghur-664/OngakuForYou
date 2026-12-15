"""Style-aware Guitar Arranger & Playability Advice Generator (Direction A).

Translates a multi-track `MusicIR` into a playable single-guitar arrangement
by respecting arrangement hierarchy (melody/riff/rhythm/bass), musical style,
section energy, and physical fretboard constraints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ongakuforyou.backends.guitar.fretboard import VoicingCandidate
from ongakuforyou.backends.guitar.optimizer import CapoEvaluation, GuitarPathOptimizer
from ongakuforyou.ir import MusicIR, NoteEvent, Section


@dataclass
class GuitarSlice:
    start_beat: float
    duration_beats: float
    bar: int
    section_name: str
    chord_symbol: str
    voicing: VoicingCandidate
    articulation: str  # normal | palm_mute | power_chord | accent | riff
    source: str  # acoustic | reconstructed | arranged
    velocity: int = 90


@dataclass
class SectionAdvice:
    section_name: str
    bar_range: str
    texture_summary: str
    tips: list[str] = field(default_factory=list)


@dataclass
class GuitarArrangement:
    title: str
    bpm: float
    time_signature: tuple[int, int]
    original_key: str
    style: str
    mode: str  # rock_rhythm | fingerstyle
    recommended_capo: int
    capo_evaluations: list[CapoEvaluation]
    slices: list[GuitarSlice]
    global_advice: list[str]
    section_advice: list[SectionAdvice]


class GuitarArranger:
    """Arranges a MusicIR into a maximally playable guitar tab with performance tips."""

    def __init__(self, optimizer: GuitarPathOptimizer | None = None) -> None:
        self.optimizer = optimizer or GuitarPathOptimizer()

    def arrange(
        self,
        ir: MusicIR,
        mode: str = "rock_rhythm",
        fixed_capo: int | None = None,
    ) -> GuitarArrangement:
        raw_events = self._select_hierarchical_events(ir, mode=mode)
        grouped = self._group_into_slices(ir, raw_events)

        pitch_slices = [g["pitches"] for g in grouped]
        if fixed_capo is not None:
            path, ev = self.optimizer.solve_viterbi(pitch_slices, capo=fixed_capo)
            best_capo = fixed_capo
            capo_evals = [ev]
        else:
            best_capo, path, capo_evals = self.optimizer.find_optimal_capo(pitch_slices)

        slices: list[GuitarSlice] = []
        for meta_slice, voicing in zip(grouped, path):
            slices.append(
                GuitarSlice(
                    start_beat=meta_slice["start_beat"],
                    duration_beats=meta_slice["duration_beats"],
                    bar=meta_slice["bar"],
                    section_name=meta_slice["section_name"],
                    chord_symbol=meta_slice["chord_symbol"],
                    voicing=voicing,
                    articulation=meta_slice["articulation"],
                    source=meta_slice["source"],
                    velocity=meta_slice["velocity"],
                )
            )

        global_advice, section_advice = self._generate_advice(
            ir=ir,
            slices=slices,
            best_capo=best_capo,
            capo_evals=capo_evals,
            mode=mode,
        )

        return GuitarArrangement(
            title=ir.meta.title,
            bpm=ir.meta.bpm,
            time_signature=ir.meta.time_signature,
            original_key=ir.meta.key,
            style=ir.meta.style,
            mode=mode,
            recommended_capo=best_capo,
            capo_evaluations=capo_evals,
            slices=slices,
            global_advice=global_advice,
            section_advice=section_advice,
        )

    def _select_hierarchical_events(self, ir: MusicIR, mode: str) -> list[NoteEvent]:
        """Select and style-adapt notes from MusicIR based on arrangement layers."""
        rhythm_track = ir.get_track_by_role("rhythm_guitar")
        riff_track = ir.get_track_by_role("riff")
        melody_track = ir.get_track_by_role("melody")
        bass_track = ir.get_track_by_role("bass")

        selected: list[NoteEvent] = []
        bpb = ir.meta.beats_per_bar

        if mode == "rock_rhythm":
            # Priority: Signature Riff in intro/fills > Rhythm Guitar (power chords / arpeggio)
            riff_beats: set[float] = set()
            if riff_track:
                for n in riff_track.notes:
                    q_beat = round(n.start_beat * 4) / 4
                    riff_beats.add(q_beat)
                    selected.append(
                        NoteEvent(
                            pitch=n.pitch,
                            start_beat=q_beat,
                            duration_beats=n.duration_beats,
                            velocity=min(120, n.velocity + 8),
                            confidence=n.confidence,
                            source=n.source,
                            articulation="riff",
                        )
                    )

            if rhythm_track:
                for n in rhythm_track.notes:
                    q_beat = round(n.start_beat * 4) / 4
                    bar = int(q_beat // bpb) + 1
                    sec = ir.get_section_for_bar(bar)
                    # Do not clash over an exposed signature riff in low/intro sections
                    if sec and sec.name.lower() == "intro" and q_beat in riff_beats:
                        continue
                    selected.append(
                        NoteEvent(
                            pitch=n.pitch,
                            start_beat=q_beat,
                            duration_beats=n.duration_beats,
                            velocity=n.velocity,
                            confidence=n.confidence,
                            source=n.source,
                            articulation=n.articulation,
                        )
                    )
        else:
            # Fingerstyle mode: merge top melody + bass root foundation + exposed riffs
            if melody_track:
                for n in melody_track.notes:
                    selected.append(
                        NoteEvent(
                            pitch=n.pitch,
                            start_beat=round(n.start_beat * 4) / 4,
                            duration_beats=n.duration_beats,
                            velocity=min(120, n.velocity + 10),
                            confidence=n.confidence,
                            source=n.source,
                            articulation="accent",
                        )
                    )
            if bass_track:
                for n in bass_track.notes:
                    # Keep bass on strong beats to leave finger room for melody
                    q_beat = round(n.start_beat * 4) / 4
                    if abs((q_beat * 2) - round(q_beat * 2)) < 1e-6:
                        selected.append(
                            NoteEvent(
                                pitch=n.pitch + 12,  # Bring bass up an octave into guitar low E-A range
                                start_beat=q_beat,
                                duration_beats=n.duration_beats,
                                velocity=max(65, n.velocity - 10),
                                confidence=n.confidence,
                                source=n.source,
                                articulation=n.articulation,
                            )
                        )
            if riff_track:
                melody_beats = {round(n.start_beat * 4) / 4 for n in (melody_track.notes if melody_track else [])}
                for n in riff_track.notes:
                    q_beat = round(n.start_beat * 4) / 4
                    if q_beat not in melody_beats:
                        selected.append(
                            NoteEvent(
                                pitch=n.pitch,
                                start_beat=q_beat,
                                duration_beats=n.duration_beats,
                                velocity=n.velocity,
                                confidence=n.confidence,
                                source=n.source,
                                articulation="riff",
                            )
                        )

        return sorted(selected, key=lambda n: (n.start_beat, n.pitch))

    def _group_into_slices(self, ir: MusicIR, events: list[NoteEvent]) -> list[dict]:
        buckets: dict[float, list[NoteEvent]] = defaultdict(list)
        for ev in events:
            buckets[ev.start_beat].append(ev)

        bpb = ir.meta.beats_per_bar
        grouped: list[dict] = []
        for beat in sorted(buckets.keys()):
            notes = buckets[beat]
            bar = int(beat // bpb) + 1
            sec = ir.get_section_for_bar(bar)
            chord = ir.get_chord_at_beat(beat)

            # Determine dominant articulation & provenance for this slice
            arts = [n.articulation for n in notes]
            if "riff" in arts:
                art = "riff"
            elif "palm_mute" in arts:
                art = "palm_mute"
            elif "power_chord" in arts:
                art = "power_chord"
            elif "accent" in arts:
                art = "accent"
            else:
                art = "normal"

            src = "reconstructed" if any(n.source == "reconstructed" for n in notes) else "acoustic"
            grouped.append(
                {
                    "start_beat": beat,
                    "duration_beats": max(n.duration_beats for n in notes),
                    "bar": bar,
                    "section_name": sec.name if sec else "Main",
                    "chord_symbol": chord.symbol if chord else "-",
                    "pitches": sorted({n.pitch for n in notes}),
                    "articulation": art,
                    "source": src,
                    "velocity": max(n.velocity for n in notes),
                }
            )
        return grouped

    def _generate_advice(
        self,
        ir: MusicIR,
        slices: list[GuitarSlice],
        best_capo: int,
        capo_evals: list[CapoEvaluation],
        mode: str,
    ) -> tuple[list[str], list[SectionAdvice]]:
        global_advice: list[str] = []

        capo0 = next((e for e in capo_evals if e.capo == 0), None)
        best_ev = next((e for e in capo_evals if e.capo == best_capo), capo_evals[0] if capo_evals else None)

        if best_ev is not None:
            if best_capo > 0 and capo0 is not None:
                reduction = (capo0.total_cost - best_ev.total_cost) / max(1e-6, capo0.total_cost) * 100.0
                global_advice.append(
                    f"变调夹建议：推荐 **Capo {best_capo} 品**（原调 {ir.meta.key}）。相比不夹变调夹，"
                    f"全曲综合演奏代价下降约 {reduction:.1f}%（空弦利用率 {best_ev.open_string_ratio * 100:.0f}%，"
                    f"大横按次数从 {capo0.barre_count} 次降至 {best_ev.barre_count} 次）。"
                )
            else:
                global_advice.append(
                    f"变调夹建议：无需变调夹（**Capo 0**，标准 EADGBE 调弦），"
                    f"当前平均把位 {best_ev.avg_fret:.1f} 品，空弦利用率 {best_ev.open_string_ratio * 100:.0f}%。"
                )

            difficulty = "入门友好"
            if best_ev.avg_cost_per_slice >= 2.2 or ir.meta.bpm >= 150:
                difficulty = "进阶（注意速度与右手耐力）"
            elif best_ev.avg_cost_per_slice >= 1.4:
                difficulty = "中级"
            global_advice.append(
                f"速度与难度评估：原速 **{ir.meta.bpm:.0f} BPM**（{ir.meta.time_signature[0]}/{ir.meta.time_signature[1]}），"
                f"改编模式为 `{mode}`，整体难度评估：**{difficulty}**。建议先用 75% 速度（约 {ir.meta.bpm * 0.75:.0f} BPM）慢练换把与节奏切分。"
            )

            reconstructed_slices = sum(1 for s in slices if s.source == "reconstructed")
            if reconstructed_slices > 0:
                global_advice.append(
                    f"混音重构提示：全曲共有 {reconstructed_slices} 个节奏切片处于原曲高失真/低频混叠区，"
                    f"已由“底鼓瞬态 + 和弦根音节奏型引擎”自动重构为干净织体（谱面中标有 `[R]`），试弹时可优先确认其律动是否合口味。"
                )

        # Per-section practical playing tips
        section_advice: list[SectionAdvice] = []
        sections = ir.sections or [Section(name="Main", start_bar=1, end_bar=ir.total_bars())]

        for sec in sections:
            sec_slices = [s for s in slices if sec.start_bar <= s.bar <= sec.end_bar]
            if not sec_slices:
                continue

            pm_count = sum(1 for s in sec_slices if s.articulation == "palm_mute")
            pc_count = sum(1 for s in sec_slices if s.articulation == "power_chord")
            riff_count = sum(1 for s in sec_slices if s.articulation == "riff")
            barre_count = sum(1 for s in sec_slices if s.voicing.is_barre)
            recon_count = sum(1 for s in sec_slices if s.source == "reconstructed")
            chords_seen = list(dict.fromkeys(s.chord_symbol for s in sec_slices if s.chord_symbol != "-"))

            tips: list[str] = []
            if chords_seen:
                tips.append(f"核心和声进行：`{' → '.join(chords_seen)}`。")

            if sec.energy >= 0.75 or (pm_count + pc_count) > len(sec_slices) * 0.4:
                texture = "高能推进 / 摇滚强力和弦与闷音律动"
                tips.append(
                    "右手技巧：标有 `P.M.` 的八分音符用右手掌根轻靠琴桥做闷音，遇到重音（底鼓落点）时放开手掌向下强力扫弦，瞬间拉开动态层次。"
                )
                tips.append("音色/力度建议：若使用电吉他建议开启失真/过载；木吉他则用拨片靠近琴桥拨弦增强颗粒感。")
            elif riff_count >= len(sec_slices) * 0.5:
                texture = "标志性主题 Riff（单音/双音主导）"
                tips.append("聚焦颗粒感与护弦：优先采用交替拨弦（Down-Up），左手闲置手指轻触未弹奏的邻弦防止杂音串扰。")
            else:
                texture = "清音分解 / 低能量铺底"
                tips.append("控制右手力度，让低音根音自然延音（Let Ring），为主唱/高潮段落留出动态对比空间。")

            if barre_count > 0:
                tips.append(f"左手省力提醒：本段包含 {barre_count} 处大横按，注意大拇指放于琴颈中后方借力，避免虎口僵硬。")
            if recon_count > 0:
                tips.append(f"本段含 {recon_count} 处低频混叠推算补全音符（带 `[R]` 标记），可视个人喜好微调扫弦密度。")

            section_advice.append(
                SectionAdvice(
                    section_name=sec.name,
                    bar_range=f"Bar {sec.start_bar}-{sec.end_bar}",
                    texture_summary=texture,
                    tips=tips,
                )
            )

        return global_advice, section_advice
