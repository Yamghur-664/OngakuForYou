"""Post-separation DSP cleanup and stem diagnostics.

Neural source separators (BS-RoFormer, HTDemucs-6s, etc.) inevitably leave
low-level cross-stem bleed (-25 dBFS to -45 dBFS) during silent passages or on
instruments that do not actually exist in the original song (for example, a
rock trio separated with a 6-stem model still produces a noisy ``piano`` file).

If those raw stems go straight into MIDI transcription, AMT models turn ghost
bleed into false notes. This module performs three clean, deterministic DSP
passes over separated WAV stems:
  1. Cross-stem relative energy bleed gating (with smooth attack/release)
  2. Stem activity detection (marking absent/empty stems as ``is_active=False``)
  3. Stereo pan estimation (``-1.0`` Left .. ``+1.0`` Right) for MIDI CC10 layering
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import struct
from typing import Any
import wave

import numpy as np

EPS = 1e-10
STANDARD_STEM_ROLES = ("vocals", "drums", "bass", "guitar", "piano", "other")


@dataclass
class BleedGateConfig:
    """Parameters controlling cross-stem bleed suppression and activity pruning."""

    frame_ms: float = 40.0
    hop_ms: float = 20.0
    # Suppress frames that are >= 22 dB quieter than the sum of all stems
    relative_threshold_db: float = -22.0
    # Suppress frames quieter than -45 dBFS regardless of relative ratio
    absolute_floor_db: float = -45.0
    # Attenuation applied to gated bleed frames (-60 dB ~ 0.001 amplitude)
    gate_attenuation_db: float = -60.0
    # Asymmetric envelope smoothing (fast open for transients, smooth tail close)
    attack_frames: int = 1
    release_frames: int = 4
    # Thresholds for deciding whether an instrument truly exists in this track
    min_active_peak_dbfs: float = -30.0
    min_active_rms_dbfs: float = -48.0
    min_active_ratio: float = 0.015


@dataclass
class StemDiagnostics:
    """Quantitative health & spatial report for a single separated stem."""

    role: str
    raw_path: str | None = None
    clean_path: str | None = None
    sample_rate: int = 44100
    duration_sec: float = 0.0
    rms_dbfs: float = -100.0
    peak_dbfs: float = -100.0
    active_ratio: float = 0.0
    bleed_gated_ratio: float = 0.0
    pan_position: float = 0.0  # -1.0 (Left) .. 0.0 (Center) .. +1.0 (Right)
    is_active: bool = True
    inactive_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StemDiagnostics:
        return cls(**data)

    def pan_label(self) -> str:
        if abs(self.pan_position) < 0.08:
            return "C"
        pct = int(round(abs(self.pan_position) * 100))
        side = "L" if self.pan_position < 0 else "R"
        return f"{side}{pct}"


def _amplitude_to_dbfs(value: float) -> float:
    return float(20.0 * math.log10(max(value, EPS)))


def _power_to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, EPS))


def load_wav_float32(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file into float32 array of shape ``(num_samples, num_channels)``.

    Uses ``soundfile`` when available (supporting float32 / 24-bit / FLAC etc.),
    and falls back to a pure stdlib + numpy RIFF/WAV reader supporting 16-bit,
    24-bit, 32-bit PCM, and 32-bit IEEE float WAV files.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"WAV file not found: {file_path}")

    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)
    except ImportError:
        pass

    try:
        with wave.open(str(file_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error:
        # Handle IEEE float32 WAV (format tag 3), which stdlib wave does not parse
        return _load_ieee_float_wav(file_path)

    if n_frames == 0:
        return np.zeros((0, n_channels), dtype=np.float32), sr

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # Unpack 24-bit signed little-endian PCM
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        packed = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        packed[:, 1:4] = raw_u8
        samples = packed.view("<i4").reshape(-1).astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in {file_path}")

    return samples.reshape(-1, n_channels), sr


def _load_ieee_float_wav(file_path: Path) -> tuple[np.ndarray, int]:
    """Minimal RIFF parser for uncompressed 32-bit IEEE float WAV files."""
    blob = file_path.read_bytes()
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF WAVE file: {file_path}")

    offset = 12
    fmt_tag = None
    n_channels = 1
    sr = 44100
    bits_per_sample = 32
    audio_bytes: bytes | None = None

    while offset + 8 <= len(blob):
        chunk_id = blob[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", blob, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_size
        if chunk_id == b"fmt " and chunk_size >= 16:
            fmt_tag, n_channels, sr, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", blob, chunk_start
            )
        elif chunk_id == b"data":
            audio_bytes = blob[chunk_start:chunk_end]
        offset = chunk_end + (chunk_size % 2)

    if fmt_tag != 3 or bits_per_sample != 32 or audio_bytes is None:
        raise ValueError(
            f"Unsupported WAV format in {file_path} (fmt_tag={fmt_tag}, bits={bits_per_sample}). "
            "Install `soundfile` for extended audio formats."
        )

    samples = np.frombuffer(audio_bytes, dtype="<f4").copy()
    return samples.reshape(-1, n_channels), sr


def save_wav_pcm16(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Save a float32 ``(num_samples, num_channels)`` array as 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")

    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(int(pcm16.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return out


def _strided_frames(signal_1d: np.ndarray, frame_len: int, hop_len: int, n_frames: int) -> np.ndarray:
    """Create a zero-copy ``(n_frames, frame_len)`` view over a contiguous 1D array."""
    arr = np.ascontiguousarray(signal_1d, dtype=np.float32)
    stride = arr.strides[0]
    return np.lib.stride_tricks.as_strided(
        arr,
        shape=(n_frames, frame_len),
        strides=(hop_len * stride, stride),
    )


def _compute_frame_energy(
    audio: np.ndarray, frame_len: int, hop_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame mono power plus left/right channel power."""
    n_samples, n_channels = audio.shape
    if n_samples == 0:
        empty = np.zeros(1, dtype=np.float64)
        return empty, empty, empty

    n_frames = max(1, 1 + max(0, n_samples - frame_len) // hop_len)
    pad_needed = max(0, (n_frames - 1) * hop_len + frame_len - n_samples)
    if pad_needed > 0:
        padded = np.pad(audio, ((0, pad_needed), (0, 0)), mode="constant")
    else:
        padded = audio

    mono = np.mean(padded, axis=1) if n_channels > 1 else padded[:, 0]
    mono_frames = _strided_frames(mono, frame_len, hop_len, n_frames)
    mono_power = np.einsum("ij,ij->i", mono_frames, mono_frames, dtype=np.float64) / frame_len

    if n_channels >= 2:
        left_frames = _strided_frames(padded[:, 0], frame_len, hop_len, n_frames)
        right_frames = _strided_frames(padded[:, 1], frame_len, hop_len, n_frames)
        left_power = np.einsum("ij,ij->i", left_frames, left_frames, dtype=np.float64) / frame_len
        right_power = np.einsum("ij,ij->i", right_frames, right_frames, dtype=np.float64) / frame_len
    else:
        left_power = mono_power
        right_power = mono_power

    return mono_power, left_power, right_power


def _smooth_gate_envelope(
    active_mask: np.ndarray,
    floor_gain: float,
    attack_frames: int,
    release_frames: int,
) -> np.ndarray:
    """Apply asymmetric attack/release smoothing to a binary frame activity mask."""
    n_frames = len(active_mask)
    target = np.where(active_mask, 1.0, floor_gain).astype(np.float64)
    gain = np.empty(n_frames, dtype=np.float64)

    atk_alpha = 1.0 / max(1, attack_frames)
    rel_alpha = 1.0 / max(1, release_frames)

    current = target[0]
    gain[0] = current
    for i in range(1, n_frames):
        tgt = target[i]
        if tgt > current:
            current = min(tgt, current + atk_alpha * (1.0 - floor_gain))
        else:
            current = max(tgt, current - rel_alpha * (1.0 - floor_gain))
        gain[i] = current
    return gain


class StemPostProcessor:
    """Clean cross-stem bleed and compute per-stem diagnostics & stereo pan."""

    def __init__(self, config: BleedGateConfig | None = None) -> None:
        self.config = config or BleedGateConfig()

    def process(
        self,
        raw_stems: dict[str, Path],
        output_dir: str | Path,
        enable_bleed_gate: bool = True,
    ) -> tuple[dict[str, Path], dict[str, StemDiagnostics]]:
        """Run bleed gating & diagnostics across all separated instrument/vocal stems.

        Parameters
        ----------
        raw_stems:
            Mapping from stem role (e.g. ``"vocals"``, ``"guitar"``, ``"piano"``)
            to its separated WAV file path.
        output_dir:
            Directory where cleaned stem WAV files will be written.
        enable_bleed_gate:
            When ``True``, writes bleed-gated WAVs into ``output_dir`` and returns
            those cleaned paths. When ``False``, computes diagnostics only and
            returns the original raw paths.
        """
        valid_roles = [r for r in raw_stems if raw_stems[r].exists()]
        if not valid_roles:
            return {}, {}

        loaded: dict[str, np.ndarray] = {}
        sample_rates: dict[str, int] = {}
        max_samples = 0

        for role in valid_roles:
            audio, sr = load_wav_float32(raw_stems[role])
            loaded[role] = audio
            sample_rates[role] = sr
            max_samples = max(max_samples, audio.shape[0])

        ref_sr = sample_rates[valid_roles[0]]
        frame_len = max(64, int(round(ref_sr * self.config.frame_ms / 1000.0)))
        hop_len = max(32, int(round(ref_sr * self.config.hop_ms / 1000.0)))

        # Align tiny 1-2 sample neural rounding offsets across stems
        aligned: dict[str, np.ndarray] = {}
        for role, audio in loaded.items():
            if audio.shape[0] < max_samples:
                pad = max_samples - audio.shape[0]
                audio = np.pad(audio, ((0, pad), (0, 0)), mode="constant")
            aligned[role] = audio

        # Compute per-frame energy for every stem and the combined cross-stem energy
        mono_powers: dict[str, np.ndarray] = {}
        left_powers: dict[str, np.ndarray] = {}
        right_powers: dict[str, np.ndarray] = {}
        for role, audio in aligned.items():
            mp, lp, rp = _compute_frame_energy(audio, frame_len=frame_len, hop_len=hop_len)
            mono_powers[role] = mp
            left_powers[role] = lp
            right_powers[role] = rp

        total_power = np.zeros_like(next(iter(mono_powers.values())))
        for mp in mono_powers.values():
            total_power += mp
        total_power = np.maximum(total_power, EPS)

        out_dir = Path(output_dir)
        if enable_bleed_gate:
            out_dir.mkdir(parents=True, exist_ok=True)

        floor_gain = 10.0 ** (self.config.gate_attenuation_db / 20.0)
        result_paths: dict[str, Path] = {}
        diagnostics: dict[str, StemDiagnostics] = {}

        for role in valid_roles:
            audio = aligned[role]
            sr = sample_rates[role]
            mp = mono_powers[role]
            lp = left_powers[role]
            rp = right_powers[role]

            frame_db = _power_to_db(mp)
            rel_db = _power_to_db(mp / total_power)

            above_floor = frame_db >= self.config.absolute_floor_db
            above_relative = rel_db >= self.config.relative_threshold_db
            active_mask = above_floor & above_relative
            bleed_mask = above_floor & (~above_relative)

            n_frames = max(1, len(active_mask))
            active_ratio = float(np.mean(active_mask))
            bleed_gated_ratio = float(np.mean(bleed_mask))

            # Estimate stereo pan exclusively on genuinely active frames
            if np.any(active_mask) and audio.shape[1] >= 2:
                l_rms = float(np.sqrt(np.mean(lp[active_mask])))
                r_rms = float(np.sqrt(np.mean(rp[active_mask])))
                pan = float(np.clip((r_rms - l_rms) / (r_rms + l_rms + EPS), -1.0, 1.0))
            else:
                pan = 0.0

            if enable_bleed_gate:
                frame_gain = _smooth_gate_envelope(
                    active_mask=active_mask,
                    floor_gain=floor_gain,
                    attack_frames=self.config.attack_frames,
                    release_frames=self.config.release_frames,
                )
                frame_centers = np.arange(n_frames) * hop_len + frame_len * 0.5
                sample_positions = np.arange(audio.shape[0], dtype=np.float64)
                sample_gain = np.interp(
                    sample_positions,
                    frame_centers,
                    frame_gain,
                    left=float(frame_gain[0]),
                    right=float(frame_gain[-1]),
                ).astype(np.float32)
                cleaned_audio = audio * sample_gain[:, np.newaxis]
                clean_path = save_wav_pcm16(out_dir / f"{role}.wav", cleaned_audio, sr)
                measured_audio = cleaned_audio
                result_paths[role] = clean_path
            else:
                clean_path = None
                measured_audio = audio
                result_paths[role] = raw_stems[role]

            peak_amp = float(np.max(np.abs(measured_audio))) if measured_audio.size else 0.0
            rms_amp = float(np.sqrt(np.mean(measured_audio**2))) if measured_audio.size else 0.0
            peak_dbfs = _amplitude_to_dbfs(peak_amp)
            rms_dbfs = _amplitude_to_dbfs(rms_amp)

            if np.any(active_mask):
                active_rms_dbfs = float(10.0 * math.log10(max(float(np.mean(mp[active_mask])), EPS)))
            else:
                active_rms_dbfs = -100.0

            is_active, reason = self._evaluate_activity(
                peak_dbfs=peak_dbfs,
                active_rms_dbfs=active_rms_dbfs,
                active_ratio=active_ratio,
            )

            diagnostics[role] = StemDiagnostics(
                role=role,
                raw_path=str(raw_stems[role]),
                clean_path=str(clean_path) if clean_path else None,
                sample_rate=sr,
                duration_sec=round(audio.shape[0] / max(1, sr), 3),
                rms_dbfs=round(rms_dbfs, 2),
                peak_dbfs=round(peak_dbfs, 2),
                active_ratio=round(active_ratio, 4),
                bleed_gated_ratio=round(bleed_gated_ratio, 4),
                pan_position=round(pan, 3),
                is_active=is_active,
                inactive_reason=reason,
            )

        return result_paths, diagnostics

    def _evaluate_activity(
        self, peak_dbfs: float, active_rms_dbfs: float, active_ratio: float
    ) -> tuple[bool, str | None]:
        if peak_dbfs < self.config.min_active_peak_dbfs:
            return (
                False,
                f"peak {peak_dbfs:.1f} dBFS < {self.config.min_active_peak_dbfs:.1f} dBFS",
            )
        if active_ratio < self.config.min_active_ratio:
            return (
                False,
                f"active {active_ratio * 100:.1f}% < {self.config.min_active_ratio * 100:.1f}%",
            )
        if active_rms_dbfs < self.config.min_active_rms_dbfs:
            return (
                False,
                f"active RMS {active_rms_dbfs:.1f} dBFS < {self.config.min_active_rms_dbfs:.1f} dBFS",
            )
        return True, None
