"""Offline unit & integration tests for the upgraded 6-stem separation engine.

Runs completely offline (no neural weights or network needed) by synthesizing
realistic stereo WAV stems with controlled cross-stem bleed, stereo panning,
and an absent/empty instrument track.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ongakuforyou.frontend import (
    DEFAULT_INSTRUMENT_MODEL,
    DEFAULT_VOCAL_MODEL,
    BleedGateConfig,
    SeparationConfig,
    StemPostProcessor,
    StemSeparator,
    classify_stem_role,
    load_wav_float32,
    save_wav_pcm16,
)


def _sine_stereo(
    freq_hz: float,
    duration_sec: float,
    sr: int = 16000,
    left_gain: float = 0.5,
    right_gain: float = 0.5,
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / sr
    wave_1d = np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    return np.stack([wave_1d * left_gain, wave_1d * right_gain], axis=1)


class _FakeCascadedRunner:
    """Simulates audio-separator for both Stage 1 (RoFormer) and Stage 2 (HTDemucs-6s)."""

    def __init__(self, sr: int = 16000, duration_sec: float = 2.0) -> None:
        self.sr = sr
        self.duration_sec = duration_sec
        self.calls: list[tuple[str, str, str]] = []

    def run_model(
        self,
        audio_path: Path,
        model_name: str,
        output_dir: Path,
        output_format: str,
        device: str,
        model_dir: Path | None = None,
    ) -> list[Path]:
        self.calls.append((audio_path.name, model_name, device))
        output_dir.mkdir(parents=True, exist_ok=True)
        n_samples = int(round(self.duration_sec * self.sr))
        half = n_samples // 2

        if model_name == DEFAULT_VOCAL_MODEL:
            # Stage 1: Clean vocals active in first half, near-silent in second half
            vocals = _sine_stereo(440.0, self.duration_sec, self.sr, 0.5, 0.5)
            vocals[half:, :] *= 0.005  # tiny residual bleed during instrumental break
            instrumental = _sine_stereo(110.0, self.duration_sec, self.sr, 0.5, 0.5)

            v_path = save_wav_pcm16(
                output_dir / f"{audio_path.stem}_(Vocals)_roformer.wav", vocals, self.sr
            )
            i_path = save_wav_pcm16(
                output_dir / f"{audio_path.stem}_(Instrumental)_roformer.wav",
                instrumental,
                self.sr,
            )
            return [v_path, i_path]

        # Stage 2 or Fast mode: 6-stem HTDemucs output
        # - drums: strong full song, centered
        # - bass: strong full song, centered
        # - guitar: strong left-panned in second half, faint bleed (-30 dB) in first half
        # - piano: ABSENT in song (only faint -42 dBFS bleed -> should be pruned!)
        # - other: strong right-panned throughout
        # - vocals: residual noisy track (should be ignored in cascaded mode, kept in fast mode)
        drums = _sine_stereo(90.0, self.duration_sec, self.sr, 0.55, 0.55)
        bass = _sine_stereo(55.0, self.duration_sec, self.sr, 0.45, 0.45)

        guitar = _sine_stereo(330.0, self.duration_sec, self.sr, 0.65, 0.12)
        guitar[:half, :] *= 0.03  # weak cross-stem bleed in first half

        piano = _sine_stereo(523.25, self.duration_sec, self.sr, 0.006, 0.006)  # ~ -44 dBFS ghost bleed
        other = _sine_stereo(659.25, self.duration_sec, self.sr, 0.10, 0.60)
        stage2_vocals = _sine_stereo(440.0, self.duration_sec, self.sr, 0.40, 0.40)

        stem_arrays = {
            "Vocals": stage2_vocals,
            "Drums": drums,
            "Bass": bass,
            "Guitar": guitar,
            "Piano": piano,
            "Other": other,
        }
        produced: list[Path] = []
        for label, arr in stem_arrays.items():
            p = save_wav_pcm16(
                output_dir / f"{audio_path.stem}_({label})_htdemucs_6s.wav",
                arr,
                self.sr,
            )
            produced.append(p)
        return produced


class TestStemRoleClassifier(unittest.TestCase):
    def test_parenthesized_tags_beat_misleading_song_titles(self) -> None:
        # Song title contains "piano" and "vocal", yet tag clearly says (Drums)
        self.assertEqual(
            classify_stem_role(Path("piano_vocal_cover_(Drums)_htdemucs_6s.wav")),
            "drums",
        )
        self.assertEqual(
            classify_stem_role(Path("guitar_solo_(Piano)_htdemucs_6s.wav")),
            "piano",
        )
        self.assertEqual(
            classify_stem_role(Path("drum_beat_(Vocals)_roformer.wav")),
            "vocals",
        )
        self.assertEqual(
            classify_stem_role(Path("vocal_duet_(Instrumental)_roformer.wav")),
            "instrumental",
        )
        self.assertEqual(
            classify_stem_role(Path("song_(No_Vocals)_model.wav")),
            "instrumental",
        )

    def test_plain_and_token_filenames(self) -> None:
        self.assertEqual(classify_stem_role(Path("piano.wav")), "piano")
        self.assertEqual(classify_stem_role(Path("song_bass.wav")), "bass")
        self.assertEqual(classify_stem_role(Path("song-other.wav")), "other")
        self.assertIsNone(classify_stem_role(Path("random_mix.wav")))


class TestStemPostProcessor(unittest.TestCase):
    def test_bleed_gate_suppresses_bleed_prunes_empty_and_estimates_pan(self) -> None:
        sr = 16000
        dur = 2.0
        half = int(sr * dur // 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Active guitar on LEFT channel in second half, weak bleed in first half
            guitar = _sine_stereo(330.0, dur, sr, left_gain=0.70, right_gain=0.10)
            guitar[:half, :] *= 0.025  # ~ -32 dB bleed during loud drums

            # Loud centered drums throughout
            drums = _sine_stereo(100.0, dur, sr, left_gain=0.60, right_gain=0.60)

            # Empty piano with tiny -44 dBFS noise floor
            piano = _sine_stereo(523.0, dur, sr, left_gain=0.006, right_gain=0.006)

            raw_stems = {
                "guitar": save_wav_pcm16(tmp_dir / "raw_guitar.wav", guitar, sr),
                "drums": save_wav_pcm16(tmp_dir / "raw_drums.wav", drums, sr),
                "piano": save_wav_pcm16(tmp_dir / "raw_piano.wav", piano, sr),
            }

            cleaned, diags = StemPostProcessor(BleedGateConfig()).process(
                raw_stems=raw_stems,
                output_dir=tmp_dir / "cleaned",
                enable_bleed_gate=True,
            )

            # 1. Empty piano stem should be marked inactive (pruned)
            self.assertFalse(diags["piano"].is_active)
            self.assertIsNotNone(diags["piano"].inactive_reason)

            # 2. Guitar and drums remain active
            self.assertTrue(diags["guitar"].is_active)
            self.assertTrue(diags["drums"].is_active)

            # 3. Guitar pan should be clearly Left (< -0.5), drums Centered (~0.0)
            self.assertLess(diags["guitar"].pan_position, -0.5)
            self.assertAlmostEqual(diags["drums"].pan_position, 0.0, delta=0.05)

            # 4. Bleed in guitar's first half should be heavily attenuated vs raw,
            #    while the active second half stays essentially untouched!
            clean_guitar, _ = load_wav_float32(cleaned["guitar"])
            raw_bleed_rms = float(np.sqrt(np.mean(guitar[: half - 1000] ** 2)))
            clean_bleed_rms = float(np.sqrt(np.mean(clean_guitar[: half - 1000] ** 2)))
            self.assertLess(clean_bleed_rms, raw_bleed_rms * 0.05)

            raw_active_rms = float(np.sqrt(np.mean(guitar[half + 1000 :] ** 2)))
            clean_active_rms = float(np.sqrt(np.mean(clean_guitar[half + 1000 :] ** 2)))
            self.assertGreater(clean_active_rms, raw_active_rms * 0.95)


class TestStemSeparatorPipeline(unittest.TestCase):
    def test_cascaded_mode_six_stems_and_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Deliberately name mix with "piano_vocal" to verify tag parsing robustness
            mix_path = save_wav_pcm16(
                tmp_dir / "piano_vocal_demo.wav",
                _sine_stereo(220.0, 2.0, 16000, 0.5, 0.5),
                16000,
            )
            runner = _FakeCascadedRunner()
            cfg = SeparationConfig(
                mode="cascaded",
                output_dir=tmp_dir / "stems_out",
                device="cpu",
                enable_bleed_gate=True,
                use_cache=True,
            )

            sep = StemSeparator(config=cfg, runner=runner)
            stems = sep.separate(mix_path)

            # Cascaded runs Stage 1 (RoFormer on mix) then Stage 2 (HTDemucs-6s on instrumental)
            self.assertEqual(len(runner.calls), 2)
            self.assertEqual(runner.calls[0][1], DEFAULT_VOCAL_MODEL)
            self.assertEqual(runner.calls[1][1], DEFAULT_INSTRUMENT_MODEL)
            self.assertIn("(Instrumental)", runner.calls[1][0])

            # Stage 1 vocal stem was kept (not overwritten by Stage 2 residual vocal stem)
            self.assertIsNotNone(stems.diagnostics["vocals"].raw_path)
            self.assertIn("stage1_vocals", str(stems.diagnostics["vocals"].raw_path))

            # All 6 stem slots + instrumental populated, and piano was automatically pruned
            self.assertIsNotNone(stems.instrumental)
            self.assertIsNotNone(stems.piano)
            self.assertFalse(stems.diagnostics["piano"].is_active)

            active = stems.active_stems()
            self.assertNotIn("piano", active)
            self.assertEqual(set(active.keys()), {"vocals", "drums", "bass", "guitar", "other"})

            # Stereo pan detection preserved in diagnostics
            self.assertLess(stems.diagnostics["guitar"].pan_position, -0.5)
            self.assertGreater(stems.diagnostics["other"].pan_position, 0.5)

            # Second run should hit cache (0 additional runner calls!)
            self.assertFalse(stems.cache_hit)
            cached_stems = sep.separate(mix_path)
            self.assertTrue(cached_stems.cache_hit)
            self.assertEqual(len(runner.calls), 2)

            # Changing mode to fast invalidates cache and executes a single pass
            fast_cfg = SeparationConfig(
                mode="fast",
                output_dir=tmp_dir / "stems_out",
                device="cpu",
                enable_bleed_gate=True,
                use_cache=True,
            )
            fast_stems = StemSeparator(config=fast_cfg, runner=runner).separate(mix_path)
            self.assertFalse(fast_stems.cache_hit)
            self.assertEqual(fast_stems.mode, "fast")
            self.assertEqual(len(runner.calls), 3)
            self.assertEqual(runner.calls[2][1], DEFAULT_INSTRUMENT_MODEL)


if __name__ == "__main__":
    unittest.main()
