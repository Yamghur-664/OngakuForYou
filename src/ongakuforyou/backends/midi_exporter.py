"""Direction B: DAW-ready layered Standard MIDI File (Type-1) exporter.

Zero-dependency pure Python SMF Type-1 writer so the project works immediately
on any Python 3.11+ environment (Windows RTX 5070 or macOS M5). Exports:
  - Track 0: Conductor track with Tempo, Time Signature, and Section Markers
  - Track 1..N: Cleanly separated arrangement layers (Melody, Riff, Harmony,
    Rhythm Guitar, Bass, Drums) with GM program assignments
"""

from __future__ import annotations

from pathlib import Path
import struct

from ongakuforyou.ir import MusicIR, NoteEvent, Track

GM_DRUM_MAP = {
    "kick": 36,
    "snare": 38,
    "hihat": 42,
    "crash": 49,
}


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as MIDI Variable-Length Quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.reverse()
    return bytes(out)


def _meta_event(meta_type: int, payload: bytes) -> bytes:
    return bytes([0xFF, meta_type]) + _encode_vlq(len(payload)) + payload


def _build_track_chunk(events: list[tuple[int, int, bytes]]) -> bytes:
    """Build an MTrk chunk from (abs_tick, sort_priority, raw_event_bytes)."""
    events_sorted = sorted(events, key=lambda e: (e[0], e[1]))
    body = bytearray()
    last_tick = 0
    for tick, _, raw in events_sorted:
        delta = max(0, tick - last_tick)
        body.extend(_encode_vlq(delta))
        body.extend(raw)
        last_tick = tick
    # End of Track meta event
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


class LayeredMidiExporter:
    """Export a MusicIR into a clean, multi-track DAW-ready `.mid` project."""

    def __init__(self, ticks_per_beat: int = 480) -> None:
        self.tpq = ticks_per_beat

    def export(self, ir: MusicIR, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        chunks: list[bytes] = [self._build_conductor_track(ir)]

        # Allocate MIDI channels 0..15, reserving channel 9 for GM Percussion
        available_channels = [ch for ch in range(16) if ch != 9]
        ch_idx = 0

        has_explicit_drum_track = any(t.is_drum or t.role == "drums" for t in ir.tracks)

        for track in ir.tracks:
            if not track.notes:
                continue
            if track.is_drum or track.role == "drums":
                channel = 9
            else:
                channel = available_channels[ch_idx % len(available_channels)]
                ch_idx += 1
            chunks.append(self._build_note_track(track, channel))

        if not has_explicit_drum_track and ir.drum_hits:
            drum_notes = [
                NoteEvent(
                    pitch=GM_DRUM_MAP.get(hit.drum_type, 36),
                    start_beat=hit.beat,
                    duration_beats=0.25,
                    velocity=hit.velocity,
                    source="acoustic",
                )
                for hit in ir.drum_hits
            ]
            drum_track = Track(
                name="Drums (Grid)",
                role="drums",
                gm_program=0,
                is_drum=True,
                notes=drum_notes,
            )
            chunks.append(self._build_note_track(drum_track, channel=9))

        header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), self.tpq)
        out.write_bytes(header + b"".join(chunks))
        return out

    def _build_conductor_track(self, ir: MusicIR) -> bytes:
        events: list[tuple[int, int, bytes]] = []
        title_bytes = ir.meta.title.encode("utf-8", errors="ignore")
        events.append((0, 0, _meta_event(0x03, title_bytes)))

        # Tempo in microseconds per quarter note
        us_per_beat = int(round(60_000_000 / max(20.0, ir.meta.bpm)))
        tempo_payload = struct.pack(">I", us_per_beat)[1:]
        events.append((0, 1, _meta_event(0x51, tempo_payload)))

        # Time Signature
        num, den = ir.meta.time_signature
        den_pow = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}.get(den, 2)
        ts_payload = bytes([num, den_pow, 24, 8])
        events.append((0, 2, _meta_event(0x58, ts_payload)))

        # Section Markers so DAWs show Intro / Verse / Chorus automatically
        bpb = ir.meta.beats_per_bar
        for sec in ir.sections:
            tick = int(round((sec.start_bar - 1) * bpb * self.tpq))
            label = f"{sec.name} (E={sec.energy:.1f})".encode("utf-8", errors="ignore")
            events.append((tick, 3, _meta_event(0x06, label)))

        # Chord annotations as MIDI text cues
        for chord in ir.chords:
            tick = int(round(chord.start_beat * self.tpq))
            events.append((tick, 4, _meta_event(0x01, f"Chord:{chord.symbol}".encode("utf-8"))))

        return _build_track_chunk(events)

    def _build_note_track(self, track: Track, channel: int) -> bytes:
        events: list[tuple[int, int, bytes]] = []
        reconstructed_count = sum(1 for n in track.notes if n.source == "reconstructed")
        suffix = f" [reconstructed:{reconstructed_count}]" if reconstructed_count else ""
        name_bytes = f"{track.name}{suffix}".encode("utf-8", errors="ignore")
        events.append((0, 0, _meta_event(0x03, name_bytes)))

        if channel != 9:
            prog = max(0, min(127, track.gm_program))
            events.append((0, 1, bytes([0xC0 | channel, prog])))

        for note in track.notes:
            pitch = max(0, min(127, int(note.pitch)))
            vel = max(1, min(127, int(note.velocity)))
            start_tick = max(0, int(round(note.start_beat * self.tpq)))
            end_tick = max(start_tick + 1, int(round(note.end_beat * self.tpq)))
            # Priority 10 for Note Off, 20 for Note On so back-to-back identical pitches never clip
            events.append((start_tick, 20, bytes([0x90 | channel, pitch, vel])))
            events.append((end_tick, 10, bytes([0x80 | channel, pitch, 0])))

        return _build_track_chunk(events)
