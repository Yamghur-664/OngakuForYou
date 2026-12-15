"""Core MusicIR dataclasses and JSON serialization.

All timing is stored in musical beats (1.0 = one quarter note in 4/4) so that
both DAW-ready layered MIDI export and human-readable guitar notation share a
strict metric grid.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitch_class_name(pitch_class: int) -> str:
    return NOTE_NAMES[pitch_class % 12]


def midi_to_note_name(midi_pitch: int) -> str:
    octave = (midi_pitch // 12) - 1
    return f"{NOTE_NAMES[midi_pitch % 12]}{octave}"


@dataclass
class SongMeta:
    title: str
    bpm: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    key: str = "C major"
    style: str = "rock"  # e.g. rock, jrock, pop_rock, acoustic, ballad

    @property
    def beats_per_bar(self) -> float:
        num, den = self.time_signature
        return num * (4.0 / den)


@dataclass
class Section:
    name: str  # e.g. Intro, Verse, Pre-Chorus, Chorus, Bridge
    start_bar: int  # 1-indexed inclusive
    end_bar: int  # 1-indexed inclusive
    energy: float = 0.5  # 0.0 (calm) .. 1.0 (wall-of-sound)
    distortion_level: float = 0.0  # 0.0 (clean) .. 1.0 (heavy distortion)
    groove_hint: str = "auto"  # auto | kick_locked | driving_8th | arpeggio | sustained


@dataclass
class ChordSpan:
    start_beat: float
    duration_beats: float
    symbol: str  # e.g. F#m, D, A, E
    root_pc: int  # 0=C .. 11=B
    quality: str = "maj"  # maj | min | 5 | 7 | sus4
    bass_pc: int | None = None  # slash chord bass pitch class if different from root

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.duration_beats

    @property
    def effective_bass_pc(self) -> int:
        return self.root_pc if self.bass_pc is None else self.bass_pc

    def chord_intervals(self) -> tuple[int, ...]:
        mapping = {
            "maj": (0, 4, 7),
            "min": (0, 3, 7),
            "5": (0, 7),
            "7": (0, 4, 7, 10),
            "min7": (0, 3, 7, 10),
            "maj7": (0, 4, 7, 11),
            "sus4": (0, 5, 7),
        }
        return mapping.get(self.quality, (0, 4, 7))


@dataclass
class DrumHit:
    beat: float
    drum_type: str  # kick | snare | hihat | crash
    velocity: int = 100


@dataclass
class NoteEvent:
    pitch: int  # MIDI pitch 0..127
    start_beat: float
    duration_beats: float
    velocity: int = 90
    confidence: float = 1.0  # 0.0..1.0 acoustic confidence
    source: str = "acoustic"  # acoustic | reconstructed | arranged
    articulation: str = "normal"  # normal | palm_mute | power_chord | accent | slide

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.duration_beats


@dataclass
class Track:
    name: str
    role: str  # melody | riff | harmony | rhythm_guitar | bass | drums
    gm_program: int = 0  # General MIDI program number (0..127)
    is_drum: bool = False
    notes: list[NoteEvent] = field(default_factory=list)


@dataclass
class MusicIR:
    meta: SongMeta
    sections: list[Section] = field(default_factory=list)
    chords: list[ChordSpan] = field(default_factory=list)
    drum_hits: list[DrumHit] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    reconstruction_log: list[str] = field(default_factory=list)

    def total_bars(self) -> int:
        if self.sections:
            return max(s.end_bar for s in self.sections)
        max_beat = 0.0
        for track in self.tracks:
            for note in track.notes:
                max_beat = max(max_beat, note.end_beat)
        for chord in self.chords:
            max_beat = max(max_beat, chord.end_beat)
        bpb = self.meta.beats_per_bar
        return max(1, int((max_beat + bpb - 1e-6) // bpb))

    def get_track_by_role(self, role: str) -> Track | None:
        for track in self.tracks:
            if track.role == role:
                return track
        return None

    def get_section_for_bar(self, bar: int) -> Section | None:
        for sec in self.sections:
            if sec.start_bar <= bar <= sec.end_bar:
                return sec
        return None

    def get_chord_at_beat(self, beat: float) -> ChordSpan | None:
        for chord in self.chords:
            if chord.start_beat - 1e-6 <= beat < chord.end_beat - 1e-6:
                return chord
        return self.chords[-1] if self.chords else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["meta"]["time_signature"] = list(self.meta.time_signature)
        return data

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> MusicIR:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        meta_raw = raw["meta"]
        meta = SongMeta(
            title=meta_raw["title"],
            bpm=float(meta_raw["bpm"]),
            time_signature=(int(meta_raw["time_signature"][0]), int(meta_raw["time_signature"][1])),
            key=meta_raw["key"],
            style=meta_raw.get("style", "rock"),
        )
        sections = [Section(**s) for s in raw.get("sections", [])]
        chords = [ChordSpan(**c) for c in raw.get("chords", [])]
        drum_hits = [DrumHit(**d) for d in raw.get("drum_hits", [])]
        tracks = [
            Track(
                name=t["name"],
                role=t["role"],
                gm_program=t.get("gm_program", 0),
                is_drum=t.get("is_drum", False),
                notes=[NoteEvent(**n) for n in t.get("notes", [])],
            )
            for t in raw.get("tracks", [])
        ]
        return cls(
            meta=meta,
            sections=sections,
            chords=chords,
            drum_hits=drum_hits,
            tracks=tracks,
            reconstruction_log=list(raw.get("reconstruction_log", [])),
        )
