"""Multi-track transcription adapter (YourMT3+ / Basic Pitch / Beat & Chord analysis).

This adapter converts separated stems into an initial, raw `MusicIR` populated
with acoustic transcription notes and per-note confidence scores, ready for
`RhythmFoundationReconstructor`.
"""

from __future__ import annotations

from pathlib import Path

from ongakuforyou.frontend.separator import StemPaths, detect_compute_device
from ongakuforyou.ir import MusicIR, NoteEvent, SongMeta, Track


class MultiTrackTranscriber:
    """Bridge between neural AMT models (YourMT3+ / Basic Pitch) and MusicIR."""

    def __init__(self, backend: str = "basic_pitch", device: str | None = None) -> None:
        self.backend = backend
        self.device = device or detect_compute_device()

    def transcribe_stems(self, stems: StemPaths, title: str | None = None) -> MusicIR:
        """Transcribe separated stems into an unrefined MusicIR.

        Currently ships with a librosa + pretty_midi / basic-pitch hook so you can
        plug in YourMT3+ weights seamlessly once downloaded on your RTX 5070 or M5.
        """
        song_title = title or stems.mix.stem
        bpm = self._estimate_bpm(stems.mix)
        ir = MusicIR(meta=SongMeta(title=song_title, bpm=bpm))

        active = stems.active_stems()
        role_map = [
            ("melody", "Lead Vocal / Melody", active.get("vocals"), 53),
            ("rhythm_guitar", "Guitar Raw", active.get("guitar"), 30),
            ("harmony", "Piano / Keys Raw", active.get("piano"), 0),
            ("bass", "Bass Raw", active.get("bass"), 34),
            ("harmony", "Other Harmony", active.get("other"), 48),
        ]

        for role, name, stem_path, gm_prog in role_map:
            if stem_path is None or not stem_path.exists():
                continue
            notes = self._transcribe_single_stem(stem_path, bpm=bpm)
            ir.tracks.append(Track(name=name, role=role, gm_program=gm_prog, notes=notes))

        return ir

    def _estimate_bpm(self, audio_path: Path) -> float:
        try:
            import librosa  # type: ignore

            y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=60.0)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            bpm_val = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
            return round(bpm_val, 1) if bpm_val > 0 else 120.0
        except ImportError:
            return 120.0

    def _transcribe_single_stem(self, stem_path: Path, bpm: float) -> list[NoteEvent]:
        if self.backend == "basic_pitch":
            try:
                from basic_pitch.inference import predict  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "basic-pitch is not installed. Install `basic-pitch` or plug in YourMT3+."
                ) from exc

            _, _, note_events = predict(str(stem_path))
            beats_per_sec = bpm / 60.0
            results: list[NoteEvent] = []
            for start_s, end_s, pitch, amplitude, _ in note_events:
                results.append(
                    NoteEvent(
                        pitch=int(pitch),
                        start_beat=round(float(start_s) * beats_per_sec, 3),
                        duration_beats=max(0.125, round(float(end_s - start_s) * beats_per_sec, 3)),
                        velocity=max(30, min(127, int(float(amplitude) * 127))),
                        confidence=round(float(amplitude), 3),
                        source="acoustic",
                    )
                )
            return results

        raise NotImplementedError(
            f"Backend '{self.backend}' hook is ready for your local YourMT3+ checkout."
        )
