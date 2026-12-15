"""Unified CLI for OngakuForYou."""

from __future__ import annotations

import argparse
from pathlib import Path

from ongakuforyou.backends.guitar import GuitarArranger, GuitarTabRenderer
from ongakuforyou.backends.midi_exporter import LayeredMidiExporter
from ongakuforyou.frontend import (
    MultiTrackTranscriber,
    RhythmFoundationReconstructor,
    StemSeparator,
    detect_compute_device,
)
from ongakuforyou.ir import MusicIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ongaku",
        description="OngakuForYou: Audio -> Layered MIDI & Playable Guitar Tab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check compute device (CUDA/MPS/CPU) & optional packages")

    p_render = sub.add_parser("render-ir", help="Render an existing MusicIR JSON to MIDI + Guitar Tab")
    p_render.add_argument("ir_json", type=Path, help="Path to song_ir.json")
    p_render.add_argument("-o", "--out", type=Path, default=Path("output/rendered"))
    p_render.add_argument("--mode", choices=["rock_rhythm", "fingerstyle"], default="rock_rhythm")
    p_render.add_argument("--capo", type=int, default=None, help="Override automatic capo search")
    p_render.add_argument("--reconstruct", action="store_true", help="Run rhythm foundation reconstruction first")

    p_audio = sub.add_parser("process", help="Full pipeline from audio file (requires .[audio] extras)")
    p_audio.add_argument("audio", type=Path, help="Input .mp3 / .wav / .flac")
    p_audio.add_argument("-o", "--out", type=Path, default=Path("output/song"))
    p_audio.add_argument("--mode", choices=["rock_rhythm", "fingerstyle"], default="rock_rhythm")

    return parser


def cmd_doctor() -> None:
    print(f"Compute device : {detect_compute_device()}")
    for pkg in ("torch", "numpy", "librosa", "audio_separator", "basic_pitch", "pretty_midi", "guitarpro"):
        try:
            __import__(pkg)
            status = "installed"
        except ImportError:
            status = "not installed (optional)"
        print(f"  - {pkg:<16}: {status}")


def cmd_render_ir(args: argparse.Namespace) -> None:
    ir = MusicIR.load_json(args.ir_json)
    if args.reconstruct:
        ir = RhythmFoundationReconstructor().reconstruct(ir)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ir.save_json(out_dir / "song_ir_processed.json")

    midi_path = LayeredMidiExporter().export(ir, out_dir / "layered_project.mid")
    arr = GuitarArranger().arrange(ir, mode=args.mode, fixed_capo=args.capo)
    renderer = GuitarTabRenderer()
    md_path = renderer.render_markdown(arr, out_dir / "guitar_tab_guide.md")
    html_path = renderer.render_interactive_html(arr, out_dir / "guitar_preview.html")
    gp5_path = renderer.export_gp5_if_available(arr, out_dir / "guitar_tab.gp5")

    print(f"[OK] Layered MIDI : {midi_path}")
    print(f"[OK] Guitar Guide : {md_path}")
    print(f"[OK] HTML Preview : {html_path}")
    if gp5_path:
        print(f"[OK] Guitar Pro 5 : {gp5_path}")


def cmd_process_audio(args: argparse.Namespace) -> None:
    stems = StemSeparator().separate(args.audio)
    raw_ir = MultiTrackTranscriber().transcribe_stems(stems)
    clean_ir = RhythmFoundationReconstructor().reconstruct(raw_ir)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ir_path = clean_ir.save_json(out_dir / "song_ir.json")
    args.ir_json = ir_path
    args.reconstruct = False
    args.capo = None
    cmd_render_ir(args)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "doctor":
        cmd_doctor()
    elif args.command == "render-ir":
        cmd_render_ir(args)
    elif args.command == "process":
        cmd_process_audio(args)


if __name__ == "__main__":
    main()
