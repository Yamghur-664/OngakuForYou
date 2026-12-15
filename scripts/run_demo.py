"""Zero-ML-dependency End-to-End Demo for OngakuForYou.

Simulates a realistic J-Rock track in F# minor (156 BPM) featuring:
  - Bars 1-2 (Intro) : Clean signature guitar Riff (high acoustic confidence)
  - Bars 3-6 (Verse) : Clean bass + light chord backing + vocal melody
  - Bars 7-10 (Chorus): Heavy distorted wall-of-sound where raw AMT bass/guitar
                        turns into muddy low-confidence noise & octave glitches,
                        while kick drum transients and chords remain clear.

Demonstrates:
  1. RhythmFoundationReconstructor cleanly repairing Bars 7-10 via kick + chord prior
  2. Direction B: Exporting a DAW-ready layered Type-1 MIDI (`layered_project.mid`)
  3. Direction A: Auto Capo search (should recommend Capo 2 -> Em/C/G/D comfort shapes),
     6x24 Viterbi DP fingering, playing advice Markdown, and interactive HTML preview.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ongakuforyou.backends.guitar import GuitarArranger, GuitarTabRenderer
from ongakuforyou.backends.midi_exporter import LayeredMidiExporter
from ongakuforyou.frontend import RhythmFoundationReconstructor
from ongakuforyou.ir import ChordSpan, DrumHit, MusicIR, NoteEvent, Section, SongMeta, Track


def build_mock_jrock_ir() -> MusicIR:
    meta = SongMeta(
        title="Midnight Starlight (J-Rock Demo)",
        bpm=156.0,
        time_signature=(4, 4),
        key="F# minor",
        style="jrock",
    )

    sections = [
        Section(name="Intro", start_bar=1, end_bar=2, energy=0.55, distortion_level=0.20, groove_hint="auto"),
        Section(name="Verse", start_bar=3, end_bar=6, energy=0.40, distortion_level=0.15, groove_hint="arpeggio"),
        Section(name="Chorus", start_bar=7, end_bar=10, energy=0.92, distortion_level=0.85, groove_hint="driving_8th"),
    ]

    # Classic F# minor progression: F#m -> D -> A -> E (Capo 2 maps cleanly to Em -> C -> G -> D!)
    chords = [
        # Intro (Bars 1-2, beats 0..8)
        ChordSpan(start_beat=0.0, duration_beats=4.0, symbol="F#m", root_pc=6, quality="min"),
        ChordSpan(start_beat=4.0, duration_beats=4.0, symbol="D", root_pc=2, quality="maj"),
        # Verse (Bars 3-6, beats 8..24)
        ChordSpan(start_beat=8.0, duration_beats=4.0, symbol="F#m", root_pc=6, quality="min"),
        ChordSpan(start_beat=12.0, duration_beats=4.0, symbol="D", root_pc=2, quality="maj"),
        ChordSpan(start_beat=16.0, duration_beats=4.0, symbol="A", root_pc=9, quality="maj"),
        ChordSpan(start_beat=20.0, duration_beats=4.0, symbol="E", root_pc=4, quality="maj"),
        # Chorus (Bars 7-10, beats 24..40)
        ChordSpan(start_beat=24.0, duration_beats=4.0, symbol="F#m", root_pc=6, quality="min"),
        ChordSpan(start_beat=28.0, duration_beats=4.0, symbol="D", root_pc=2, quality="maj"),
        ChordSpan(start_beat=32.0, duration_beats=4.0, symbol="A", root_pc=9, quality="maj"),
        ChordSpan(start_beat=36.0, duration_beats=4.0, symbol="E", root_pc=4, quality="maj"),
    ]

    # Drum grid across all 10 bars (clear kick transients even during Chorus distortion!)
    drum_hits: list[DrumHit] = []
    for bar in range(1, 11):
        base = (bar - 1) * 4.0
        if bar <= 2:
            drum_hits.append(DrumHit(base + 0.0, "hihat", 80))
            drum_hits.append(DrumHit(base + 2.0, "hihat", 80))
        elif bar <= 6:
            drum_hits.extend([
                DrumHit(base + 0.0, "kick", 95),
                DrumHit(base + 1.0, "snare", 88),
                DrumHit(base + 2.5, "kick", 90),
                DrumHit(base + 3.0, "snare", 92),
            ])
        else:
            # High-energy rock chorus drums
            drum_hits.extend([
                DrumHit(base + 0.0, "crash" if bar == 7 else "hihat", 110),
                DrumHit(base + 0.0, "kick", 115),
                DrumHit(base + 1.0, "snare", 110),
                DrumHit(base + 1.5, "kick", 105),
                DrumHit(base + 2.0, "kick", 110),
                DrumHit(base + 3.0, "snare", 112),
                DrumHit(base + 3.5, "kick", 102),
            ])

    # Track 1: Signature Intro Riff (clean high confidence)
    riff_notes = [
        NoteEvent(66, 0.0, 0.5, 100, 0.95),  # F#4
        NoteEvent(69, 0.5, 0.5, 96, 0.94),   # A4
        NoteEvent(73, 1.0, 0.5, 102, 0.96),  # C#5
        NoteEvent(71, 1.5, 0.5, 95, 0.93),   # B4
        NoteEvent(69, 2.0, 1.0, 98, 0.95),   # A4
        NoteEvent(66, 3.0, 1.0, 94, 0.95),   # F#4
        NoteEvent(62, 4.0, 0.5, 98, 0.95),   # D4
        NoteEvent(66, 4.5, 0.5, 96, 0.94),   # F#4
        NoteEvent(69, 5.0, 1.0, 104, 0.96),  # A4
        NoteEvent(68, 6.0, 1.0, 98, 0.94),   # G#4
        NoteEvent(64, 7.0, 1.0, 96, 0.95),   # E4
    ]

    # Track 2: Lead Vocal Melody (Verse + Chorus)
    melody_notes = [
        # Verse
        NoteEvent(66, 8.0, 1.0, 92, 0.92), NoteEvent(69, 9.0, 1.0, 95, 0.92), NoteEvent(68, 10.0, 2.0, 90, 0.91),
        NoteEvent(66, 12.0, 1.0, 92, 0.92), NoteEvent(62, 13.0, 1.0, 90, 0.91), NoteEvent(64, 14.0, 2.0, 92, 0.92),
        NoteEvent(69, 16.0, 1.5, 96, 0.93), NoteEvent(68, 17.5, 0.5, 90, 0.91), NoteEvent(66, 18.0, 2.0, 92, 0.92),
        NoteEvent(64, 20.0, 2.0, 90, 0.91), NoteEvent(68, 22.0, 2.0, 94, 0.92),
        # Chorus (soaring high melody)
        NoteEvent(73, 24.0, 1.0, 110, 0.95), NoteEvent(73, 25.0, 0.5, 106, 0.94), NoteEvent(71, 25.5, 0.5, 104, 0.94),
        NoteEvent(69, 26.0, 2.0, 108, 0.95),
        NoteEvent(74, 28.0, 1.5, 112, 0.95), NoteEvent(73, 29.5, 0.5, 106, 0.94), NoteEvent(69, 30.0, 2.0, 108, 0.95),
        NoteEvent(73, 32.0, 1.0, 110, 0.95), NoteEvent(76, 33.0, 1.0, 114, 0.96), NoteEvent(73, 34.0, 2.0, 108, 0.95),
        NoteEvent(71, 36.0, 2.0, 110, 0.95), NoteEvent(68, 38.0, 2.0, 106, 0.94),
    ]

    # Track 3: Raw Bass — clean in Verse (Bars 3-6), MUDDY LOW-CONFIDENCE GLITCHES in Chorus (Bars 7-10)!
    raw_bass_notes = [
        # Intro light bass
        NoteEvent(42, 0.0, 4.0, 82, 0.88),
        NoteEvent(38, 4.0, 4.0, 82, 0.88),
        # Verse clean bass
        NoteEvent(42, 8.0, 2.0, 86, 0.90), NoteEvent(42, 10.5, 1.5, 84, 0.88),
        NoteEvent(38, 12.0, 2.0, 86, 0.90), NoteEvent(38, 14.5, 1.5, 84, 0.88),
        NoteEvent(45, 16.0, 2.0, 88, 0.91), NoteEvent(45, 18.5, 1.5, 84, 0.88),
        NoteEvent(40, 20.0, 2.0, 86, 0.90), NoteEvent(40, 22.5, 1.5, 84, 0.88),
        # Chorus muddy distorted AMT artifacts (wrong harmonics, off-grid timings, low confidence!)
        NoteEvent(43, 24.13, 0.22, 60, 0.28), NoteEvent(54, 25.41, 0.19, 55, 0.31),
        NoteEvent(39, 28.08, 0.30, 58, 0.25), NoteEvent(50, 29.77, 0.18, 52, 0.22),
        NoteEvent(46, 32.19, 0.25, 56, 0.29), NoteEvent(57, 34.12, 0.20, 50, 0.24),
        NoteEvent(41, 36.05, 0.27, 54, 0.26),
    ]

    # Track 4: Raw Rhythm Guitar — clean arpeggios in Verse, muddy in Chorus
    raw_rhythm_notes = [
        # Verse clean arpeggios (F#m, D, A, E)
        NoteEvent(42, 8.0, 1.0, 76, 0.86), NoteEvent(49, 9.0, 1.0, 72, 0.85), NoteEvent(54, 10.0, 1.0, 74, 0.86), NoteEvent(57, 11.0, 1.0, 74, 0.85),
        NoteEvent(50, 12.0, 1.0, 76, 0.86), NoteEvent(57, 13.0, 1.0, 72, 0.85), NoteEvent(62, 14.0, 1.0, 74, 0.86), NoteEvent(66, 15.0, 1.0, 74, 0.85),
        NoteEvent(45, 16.0, 1.0, 76, 0.86), NoteEvent(52, 17.0, 1.0, 72, 0.85), NoteEvent(57, 18.0, 1.0, 74, 0.86), NoteEvent(61, 19.0, 1.0, 74, 0.85),
        NoteEvent(40, 20.0, 1.0, 76, 0.86), NoteEvent(47, 21.0, 1.0, 72, 0.85), NoteEvent(52, 22.0, 1.0, 74, 0.86), NoteEvent(56, 23.0, 1.0, 74, 0.85),
        # Chorus muddy fragments
        NoteEvent(55, 24.3, 0.2, 62, 0.25), NoteEvent(61, 28.6, 0.2, 60, 0.22),
    ]

    return MusicIR(
        meta=meta,
        sections=sections,
        chords=chords,
        drum_hits=drum_hits,
        tracks=[
            Track(name="Lead Vocal", role="melody", gm_program=53, notes=melody_notes),
            Track(name="Signature Guitar Riff", role="riff", gm_program=27, notes=riff_notes),
            Track(name="Rhythm Guitar", role="rhythm_guitar", gm_program=30, notes=raw_rhythm_notes),
            Track(name="Electric Bass", role="bass", gm_program=34, notes=raw_bass_notes),
        ],
    )


def main() -> None:
    out_dir = ROOT / "output" / "demo_jrock"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("==> 1. 构建模拟 J-Rock (F# minor, 156 BPM) 原始初扒 MusicIR...")
    raw_ir = build_mock_jrock_ir()
    raw_ir.save_json(out_dir / "song_ir_raw.json")
    LayeredMidiExporter().export(raw_ir, out_dir / "01_before_reconstruct_raw.mid")

    print("==> 2. 运行摇滚基底“底鼓+和弦+节奏型”重构引擎...")
    clean_ir = RhythmFoundationReconstructor().reconstruct(raw_ir)
    clean_ir.save_json(out_dir / "song_ir.json")
    for line in clean_ir.reconstruction_log:
        print("   ", line)

    print("==> 3. [方向 B] 导出工程级分层 MIDI...")
    midi_path = LayeredMidiExporter().export(clean_ir, out_dir / "layered_project.mid")

    print("==> 4. [方向 A] 运行吉他全局 Capo 寻优 + 6x24 Viterbi DP + 风格化演奏建议...")
    arr = GuitarArranger().arrange(clean_ir, mode="rock_rhythm")
    renderer = GuitarTabRenderer()
    md_path = renderer.render_markdown(arr, out_dir / "guitar_tab_guide.md")
    html_path = renderer.render_interactive_html(arr, out_dir / "guitar_preview.html")
    gp5_path = renderer.export_gp5_if_available(arr, out_dir / "guitar_tab.gp5")

    print("\n================ Demo 运行完成 ================")
    print(f"推荐变调夹        : Capo {arr.recommended_capo} (原调 {arr.original_key})")
    print(f"吉他切片总数      : {len(arr.slices)}")
    print(f"方向 B 分层 MIDI  : {midi_path}")
    print(f"方向 A 演奏指南   : {md_path}")
    print(f"方向 A 互动预览页 : {html_path}")
    if gp5_path:
        print(f"方向 A GP5 文件   : {gp5_path}")
    else:
        print("方向 A GP5 文件   : (未安装 pyguitarpro，跳过 .gp5；安装 `uv pip install -e .[guitar]` 即可启用)")


if __name__ == "__main__":
    main()
