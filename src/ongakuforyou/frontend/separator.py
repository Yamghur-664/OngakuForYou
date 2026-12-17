"""Source separation engine supporting CUDA (RTX), MPS (Apple Silicon), and CPU.

Provides a dual-mode 6-stem separation pipeline tailored for Direction B
(Audio -> Clean Multi-Instrument Stems -> Layered DAW MIDI):
  - ``cascaded`` (default, highest quality):
      Stage 1: BS-RoFormer / Mel-Band RoFormer separates ``vocals`` + ``instrumental``
      Stage 2: HTDemucs-6s splits ``instrumental`` into ``drums``, ``bass``,
               ``guitar``, ``piano``, and ``other`` (preventing vocal bleed)
  - ``fast`` (single-pass):
      Single HTDemucs-6s pass directly on the stereo mix

After neural separation, ``StemPostProcessor`` applies cross-stem bleed gating,
detects absent/empty stems so downstream AMT skips ghost tracks, estimates
stereo pan per instrument, and persists a cache manifest (``stems_manifest.json``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Literal, Protocol

from ongakuforyou.frontend.stem_cleaner import (
    STANDARD_STEM_ROLES,
    BleedGateConfig,
    StemDiagnostics,
    StemPostProcessor,
)

DEFAULT_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_INSTRUMENT_MODEL = "htdemucs_6s.yaml"
SeparationMode = Literal["cascaded", "fast"]

_ROLE_ALIASES: dict[str, str] = {
    "vocals": "vocals",
    "vocal": "vocals",
    "instrumental": "instrumental",
    "no_vocals": "instrumental",
    "no vocals": "instrumental",
    "accompaniment": "instrumental",
    "inst": "instrumental",
    "drums": "drums",
    "drum": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "piano": "piano",
    "other": "other",
}

# Matches audio-separator's parenthesized stem tag, e.g. `song_(Drums)_htdemucs_6s.wav`
_PAREN_TAG_RE = re.compile(r"\(([^()]+)\)")


def detect_compute_device() -> str:
    """Auto-detect the best PyTorch device across CUDA, Apple Silicon MPS, and CPU."""
    try:
        import torch  # type: ignore
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def check_ffmpeg_available() -> str | None:
    """Return the path to ``ffmpeg`` if installed on PATH or standard Homebrew paths."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    return None


def classify_stem_role(path: Path) -> str | None:
    """Classify a separated audio filename into a canonical stem role.

    Checks parenthesized tags (such as ``_(Drums)_`` from ``audio-separator``)
    before falling back to filename stem tokens, so song titles containing words
    like ``vocal`` or ``piano`` never hijack other stems.
    """
    # 1. Inspect parenthesized tags from right to left (audio-separator convention)
    for raw_tag in reversed(_PAREN_TAG_RE.findall(path.stem)):
        normalized = raw_tag.strip().lower().replace("-", "_")
        if normalized in _ROLE_ALIASES:
            return _ROLE_ALIASES[normalized]

    # 2. Exact stem name (e.g. `vocals.wav`, `piano.wav`)
    stem_lower = path.stem.lower()
    if stem_lower in _ROLE_ALIASES:
        return _ROLE_ALIASES[stem_lower]

    # 3. Trailing token fallback (e.g. `track_drums.wav`, `track-bass.wav`)
    tokens = [tok for tok in re.split(r"[\s_\-]+", stem_lower) if tok]
    if len(tokens) >= 2 and f"{tokens[-2]}_{tokens[-1]}" in _ROLE_ALIASES:
        return _ROLE_ALIASES[f"{tokens[-2]}_{tokens[-1]}"]
    if tokens and tokens[-1] in _ROLE_ALIASES:
        return _ROLE_ALIASES[tokens[-1]]
    return None


class SeparationRunner(Protocol):
    """Pluggable low-level runner interface (audio-separator in prod, fakes in tests)."""

    def run_model(
        self,
        audio_path: Path,
        model_name: str,
        output_dir: Path,
        output_format: str,
        device: str,
        model_dir: Path | None = None,
    ) -> list[Path]: ...


class AudioSeparatorRunner:
    """Default production runner backed by ``audio-separator``."""

    def run_model(
        self,
        audio_path: Path,
        model_name: str,
        output_dir: Path,
        output_format: str,
        device: str,
        model_dir: Path | None = None,
    ) -> list[Path]:
        if audio_path.suffix.lower() != ".wav" and check_ffmpeg_available() is None:
            raise RuntimeError(
                f"ffmpeg is required to decode '{audio_path.suffix}' audio files. "
                "Install it on macOS with `brew install ffmpeg` "
                "(or `winget install Gyan.FFmpeg` on Windows), then re-run."
            )

        try:
            from audio_separator.separator import Separator  # type: ignore
        except ImportError as exc:
            if getattr(exc, "name", None) == "onnxruntime":
                raise RuntimeError(
                    "onnxruntime is required by audio-separator. "
                    "Install it with `uv pip install onnxruntime` "
                    "(or `onnxruntime-gpu` on CUDA)."
                ) from exc
            raise RuntimeError(
                "audio-separator is not installed. Run `uv pip install -e '.[audio]'` "
                "(and PyTorch CUDA 12.8 on RTX 5070, or standard PyTorch on Apple Silicon)."
            ) from exc

        output_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "output_dir": str(output_dir),
            "output_format": output_format,
        }

        # Pass optional hardware/device/model-dir flags only when supported by the installed version
        sig_params = inspect.signature(Separator.__init__).parameters
        if model_dir is not None and "model_file_dir" in sig_params:
            model_dir.mkdir(parents=True, exist_ok=True)
            kwargs["model_file_dir"] = str(model_dir)
        if "use_autocast" in sig_params and device in ("cuda", "mps"):
            kwargs["use_autocast"] = device == "cuda"
        if "torch_device" in sig_params:
            kwargs["torch_device"] = device

        # Ensure Homebrew ffmpeg is discoverable by subprocesses if needed
        ffmpeg_bin = check_ffmpeg_available()
        if ffmpeg_bin:
            ffmpeg_dir = str(Path(ffmpeg_bin).parent)
            if ffmpeg_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{ffmpeg_dir}:{os.environ.get('PATH', '')}"

        separator = Separator(**kwargs)
        separator.load_model(model_filename=model_name)
        produced_raw = separator.separate(str(audio_path))
        produced: list[Path] = []
        for item in produced_raw:
            p = Path(item)
            produced.append(p if p.is_absolute() else (output_dir / p.name))
        return produced


@dataclass
class SeparationConfig:
    """Configuration for dual-mode source separation and post-DSP bleed cleanup."""

    mode: SeparationMode = "cascaded"
    vocal_model: str = DEFAULT_VOCAL_MODEL
    instrument_model: str = DEFAULT_INSTRUMENT_MODEL
    output_dir: Path = Path("cache/stems")
    model_dir: Path = Path("models/audio-separator")
    output_format: str = "WAV"
    device: str | None = None
    enable_bleed_gate: bool = True
    bleed_gate: BleedGateConfig = field(default_factory=BleedGateConfig)
    use_cache: bool = True
    force: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.model_dir = Path(self.model_dir)
        if self.mode not in ("cascaded", "fast"):
            raise ValueError(f"Unsupported separation mode: {self.mode!r} (expected 'cascaded' or 'fast')")

    def cache_signature_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "vocal_model": self.vocal_model if self.mode == "cascaded" else None,
            "instrument_model": self.instrument_model,
            "output_format": self.output_format,
            "enable_bleed_gate": self.enable_bleed_gate,
            "bleed_gate": asdict(self.bleed_gate) if self.enable_bleed_gate else None,
        }


@dataclass
class StemPaths:
    """Separated 6-stem paths plus optional instrumental mix and per-stem diagnostics."""

    mix: Path
    instrumental: Path | None = None
    vocals: Path | None = None
    drums: Path | None = None
    bass: Path | None = None
    guitar: Path | None = None
    piano: Path | None = None
    other: Path | None = None
    diagnostics: dict[str, StemDiagnostics] = field(default_factory=dict)
    manifest_path: Path | None = None
    mode: str = "cascaded"
    cache_hit: bool = False

    def stem_dict(self, include_instrumental: bool = False) -> dict[str, Path]:
        mapping: dict[str, Path] = {}
        roles = (*STANDARD_STEM_ROLES, "instrumental") if include_instrumental else STANDARD_STEM_ROLES
        for role in roles:
            p = getattr(self, role)
            if p is not None:
                mapping[role] = p
        return mapping

    def active_stems(self) -> dict[str, Path]:
        """Return only stems verified as musically active (pruning silent/empty stems)."""
        present = self.stem_dict(include_instrumental=False)
        if not self.diagnostics:
            return present
        return {
            role: path
            for role, path in present.items()
            if role not in self.diagnostics or self.diagnostics[role].is_active
        }

    def summary_lines(self) -> list[str]:
        """Format a human-readable diagnostic table for CLI output."""
        lines = [
            f"Separation Mode : {self.mode} ({'cache hit' if self.cache_hit else 'fresh run'})",
            f"Source Mix      : {self.mix}",
        ]
        if self.instrumental:
            lines.append(f"Instrumental    : {self.instrumental}")
        lines.append("-" * 78)
        lines.append(
            f"{'Stem':<10} {'Status':<8} {'RMS dB':>8} {'Peak dB':>8} "
            f"{'Active%':>8} {'Gated%':>8} {'Pan':>6}  Notes"
        )
        lines.append("-" * 78)
        for role in STANDARD_STEM_ROLES:
            path = getattr(self, role)
            diag = self.diagnostics.get(role)
            if path is None:
                lines.append(f"{role:<10} {'MISSING':<8} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>6}")
                continue
            if diag is None:
                lines.append(f"{role:<10} {'RAW':<8} {'-':>8} {'-':>8} {'-':>8} {'-':>8} {'-':>6}  {path.name}")
                continue
            status = "ACTIVE" if diag.is_active else "PRUNED"
            note = diag.inactive_reason or path.name
            lines.append(
                f"{role:<10} {status:<8} {diag.rms_dbfs:>8.1f} {diag.peak_dbfs:>8.1f} "
                f"{diag.active_ratio * 100:>7.1f}% {diag.bleed_gated_ratio * 100:>7.1f}% "
                f"{diag.pan_label():>6}  {note}"
            )
        return lines

    def to_manifest_dict(self, fingerprint: str, config: SeparationConfig) -> dict[str, Any]:
        return {
            "version": 2,
            "fingerprint": fingerprint,
            "mix": str(self.mix),
            "mode": self.mode,
            "config": config.cache_signature_dict(),
            "stems": {
                role: str(path)
                for role, path in self.stem_dict(include_instrumental=True).items()
            },
            "diagnostics": {
                role: diag.to_dict() for role, diag in self.diagnostics.items()
            },
        }

    @classmethod
    def from_manifest_dict(cls, data: dict[str, Any], manifest_path: Path) -> StemPaths:
        stems_map = data.get("stems", {})
        diagnostics_map = {
            role: StemDiagnostics.from_dict(diag_raw)
            for role, diag_raw in data.get("diagnostics", {}).items()
        }
        return cls(
            mix=Path(data["mix"]),
            instrumental=Path(stems_map["instrumental"]) if "instrumental" in stems_map else None,
            vocals=Path(stems_map["vocals"]) if "vocals" in stems_map else None,
            drums=Path(stems_map["drums"]) if "drums" in stems_map else None,
            bass=Path(stems_map["bass"]) if "bass" in stems_map else None,
            guitar=Path(stems_map["guitar"]) if "guitar" in stems_map else None,
            piano=Path(stems_map["piano"]) if "piano" in stems_map else None,
            other=Path(stems_map["other"]) if "other" in stems_map else None,
            diagnostics=diagnostics_map,
            manifest_path=manifest_path,
            mode=data.get("mode", "cascaded"),
            cache_hit=True,
        )


def _compute_cache_fingerprint(audio_path: Path, config: SeparationConfig) -> str:
    """Compute a fast content + config fingerprint for cache reuse."""
    stat = audio_path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(stat.st_size).encode("utf-8"))
    with audio_path.open("rb") as fh:
        head = fh.read(65536)
        hasher.update(head)
        if stat.st_size > 65536:
            fh.seek(max(0, stat.st_size - 65536))
            hasher.update(fh.read(65536))
    cfg_json = json.dumps(config.cache_signature_dict(), sort_keys=True)
    hasher.update(cfg_json.encode("utf-8"))
    return hasher.hexdigest()[:24]


class StemSeparator:
    """Separate a stereo mix into clean, bleed-gated 6-stem tracks for AMT."""

    def __init__(
        self,
        model_name: str | None = None,
        output_dir: str | Path | None = None,
        device: str | None = None,
        *,
        mode: SeparationMode | None = None,
        vocal_model: str | None = None,
        enable_bleed_gate: bool | None = None,
        use_cache: bool | None = None,
        force: bool | None = None,
        config: SeparationConfig | None = None,
        runner: SeparationRunner | None = None,
    ) -> None:
        cfg = config if config is not None else SeparationConfig()
        if mode is not None:
            cfg.mode = mode
        if model_name is not None:
            cfg.instrument_model = model_name
        if vocal_model is not None:
            cfg.vocal_model = vocal_model
        if output_dir is not None:
            cfg.output_dir = Path(output_dir)
        if device is not None:
            cfg.device = device
        if enable_bleed_gate is not None:
            cfg.enable_bleed_gate = enable_bleed_gate
        if use_cache is not None:
            cfg.use_cache = use_cache
        if force is not None:
            cfg.force = force

        self.config = cfg
        self.model_name = cfg.instrument_model
        self.output_dir = cfg.output_dir
        self.device = cfg.device or detect_compute_device()
        self.runner: SeparationRunner = runner or AudioSeparatorRunner()
        self.post_processor = StemPostProcessor(cfg.bleed_gate)

    def separate(self, audio_path: str | Path) -> StemPaths:
        """Run source separation + post-DSP cleanup and return ``StemPaths``."""
        src = Path(audio_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Audio file not found: {src}")

        target_dir = self.output_dir / src.stem
        manifest_path = target_dir / "stems_manifest.json"
        fingerprint = _compute_cache_fingerprint(src, self.config)

        if self.config.use_cache and not self.config.force:
            cached = self._try_load_cache(manifest_path, fingerprint)
            if cached is not None:
                return cached

        target_dir.mkdir(parents=True, exist_ok=True)
        raw_stems, instrumental_path = self._run_neural_stages(src, target_dir)

        cleaned_paths, diagnostics = self.post_processor.process(
            raw_stems=raw_stems,
            output_dir=target_dir / "cleaned",
            enable_bleed_gate=self.config.enable_bleed_gate,
        )

        stems = StemPaths(
            mix=src,
            instrumental=instrumental_path,
            vocals=cleaned_paths.get("vocals"),
            drums=cleaned_paths.get("drums"),
            bass=cleaned_paths.get("bass"),
            guitar=cleaned_paths.get("guitar"),
            piano=cleaned_paths.get("piano"),
            other=cleaned_paths.get("other"),
            diagnostics=diagnostics,
            manifest_path=manifest_path,
            mode=self.config.mode,
            cache_hit=False,
        )

        manifest_data = stems.to_manifest_dict(fingerprint=fingerprint, config=self.config)
        manifest_path.write_text(
            json.dumps(manifest_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return stems

    def _run_neural_stages(
        self, src: Path, target_dir: Path
    ) -> tuple[dict[str, Path], Path | None]:
        raw_root = target_dir / "raw"

        if self.config.mode == "cascaded":
            # Stage 1: High-precision vocal / instrumental peel (BS-RoFormer)
            stage1_dir = raw_root / "stage1_vocals"
            stage1_files = self.runner.run_model(
                audio_path=src,
                model_name=self.config.vocal_model,
                output_dir=stage1_dir,
                output_format=self.config.output_format,
                device=self.device,
                model_dir=self.config.model_dir,
            )
            stage1_map = self._map_outputs(stage1_files)
            vocals_path = stage1_map.get("vocals")
            instrumental_path = stage1_map.get("instrumental")
            if instrumental_path is None:
                raise RuntimeError(
                    f"Stage 1 vocal separator ({self.config.vocal_model}) did not produce "
                    f"an Instrumental stem. Outputs: {[p.name for p in stage1_files]}"
                )

            # Stage 2: 6-stem multi-instrument split on the vocal-free instrumental
            stage2_dir = raw_root / "stage2_instruments"
            stage2_files = self.runner.run_model(
                audio_path=instrumental_path,
                model_name=self.config.instrument_model,
                output_dir=stage2_dir,
                output_format=self.config.output_format,
                device=self.device,
                model_dir=self.config.model_dir,
            )
            stage2_map = self._map_outputs(stage2_files)

            combined: dict[str, Path] = {}
            if vocals_path is not None:
                combined["vocals"] = vocals_path
            elif "vocals" in stage2_map:
                combined["vocals"] = stage2_map["vocals"]

            for role in ("drums", "bass", "guitar", "piano", "other"):
                if role in stage2_map:
                    combined[role] = stage2_map[role]
            return combined, instrumental_path

        # Fast mode: single-pass 6-stem separation directly on the stereo mix
        fast_dir = raw_root / "fast_6stem"
        fast_files = self.runner.run_model(
            audio_path=src,
            model_name=self.config.instrument_model,
            output_dir=fast_dir,
            output_format=self.config.output_format,
            device=self.device,
            model_dir=self.config.model_dir,
        )
        fast_map = self._map_outputs(fast_files)
        combined = {role: fast_map[role] for role in STANDARD_STEM_ROLES if role in fast_map}
        return combined, fast_map.get("instrumental")

    @staticmethod
    def _map_outputs(paths: list[Path]) -> dict[str, Path]:
        mapped: dict[str, Path] = {}
        for p in paths:
            role = classify_stem_role(p)
            if role is not None:
                mapped[role] = p
        return mapped

    @staticmethod
    def _try_load_cache(manifest_path: Path, expected_fingerprint: str) -> StemPaths | None:
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if data.get("version") != 2 or data.get("fingerprint") != expected_fingerprint:
            return None

        stems_map = data.get("stems", {})
        if not stems_map:
            return None
        for path_str in stems_map.values():
            if not Path(path_str).is_file():
                return None

        return StemPaths.from_manifest_dict(data, manifest_path=manifest_path)
