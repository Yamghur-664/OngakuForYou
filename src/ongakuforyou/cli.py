"""Unified CLI for OngakuForYou."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct execution (e.g. IDE "Run" button) even before `pip install -e .`
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ongakuforyou.backends.guitar import GuitarArranger, GuitarTabRenderer
from ongakuforyou.backends.midi_exporter import LayeredMidiExporter
from ongakuforyou.frontend import (
    MultiTrackTranscriber,
    RhythmFoundationReconstructor,
    SeparationConfig,
    StemSeparator,
    check_ffmpeg_available,
    detect_compute_device,
)
from ongakuforyou.ir import MusicIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ongaku",
        description="OngakuForYou: Audio -> Clean Stems -> Layered MIDI & Playable Guitar Tab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check compute device (CUDA/MPS/CPU), ffmpeg & optional packages")

    p_sep = sub.add_parser(
        "separate",
        help="Separate an audio file into clean 6 stems with bleed gating & diagnostics",
    )
    p_sep.add_argument("audio", type=Path, help="Input .mp3 / .wav / .flac / .m4a")
    p_sep.add_argument("-o", "--out", type=Path, default=Path("cache/stems"))
    p_sep.add_argument(
        "--mode",
        choices=["cascaded", "fast"],
        default="cascaded",
        help="cascaded (RoFormer + HTDemucs-6s, higher quality) or fast (single-pass HTDemucs-6s)",
    )
    p_sep.add_argument(
        "--fast",
        action="store_true",
        help="Shorthand for --mode fast (single-pass 6-stem separation)",
    )
    p_sep.add_argument(
        "--no-bleed-gate",
        action="store_true",
        help="Disable post-separation cross-stem bleed gating (compute diagnostics only)",
    )
    p_sep.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached stems and force fresh neural separation",
    )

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
    p_audio.add_argument("--fast", action="store_true", help="Use fast single-pass 6-stem separation")
    p_audio.add_argument("--no-bleed-gate", action="store_true", help="Disable bleed gating on separated stems")
    p_audio.add_argument("--force-separate", action="store_true", help="Ignore cached separated stems")

    return parser


def cmd_doctor() -> None:
    print(f"Compute device : {detect_compute_device()}")
    ffmpeg_path = check_ffmpeg_available()
    print(f"ffmpeg         : {ffmpeg_path or 'not found (needed for .mp3/.m4a; brew install ffmpeg)'}")
    for pkg in (
        "torch",
        "numpy",
        "scipy",
        "soundfile",
        "librosa",
        "onnxruntime",
        "audio_separator",
        "basic_pitch",
        "pretty_midi",
        "guitarpro",
    ):
        try:
            __import__(pkg)
            status = "installed"
        except ImportError:
            status = "not installed (optional)"
        print(f"  - {pkg:<16}: {status}")


def cmd_separate(args: argparse.Namespace) -> None:
    sep_mode = "fast" if args.fast else args.mode
    cfg = SeparationConfig(
        mode=sep_mode,
        output_dir=args.out,
        enable_bleed_gate=not args.no_bleed_gate,
        force=args.force,
    )
    stems = StemSeparator(config=cfg).separate(args.audio)
    for line in stems.summary_lines():
        print(line)
    if stems.manifest_path:
        print(f"\n[OK] Stem manifest: {stems.manifest_path}")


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
    sep_cfg = SeparationConfig(
        mode="fast" if args.fast else "cascaded",
        enable_bleed_gate=not args.no_bleed_gate,
        force=args.force_separate,
    )
    stems = StemSeparator(config=sep_cfg).separate(args.audio)
    for line in stems.summary_lines():
        print(line)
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
    # If invoked with no arguments (e.g. clicking IDE Run on cli.py), show help + doctor
    if len(sys.argv) == 1:
        parser.print_help()
        print("\n--- Environment Check (ongaku doctor) ---")
        cmd_doctor()
        return

    args = parser.parse_args()
    if args.command == "doctor":
        cmd_doctor()
    elif args.command == "separate":
        cmd_separate(args)
    elif args.command == "render-ir":
        cmd_render_ir(args)
    elif args.command == "process":
        cmd_process_audio(args)


if __name__ == "__main__":
    main()
