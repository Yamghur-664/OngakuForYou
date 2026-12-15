"""Source separation adapter supporting CUDA (RTX 5070) and MPS (Apple Silicon M5).

Wraps `audio-separator` (BS-RoFormer / Mel-Band RoFormer / HTDemucs) behind a
clean interface so downstream reconstruction & backends never depend directly
on model-specific details.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def detect_compute_device() -> str:
    """Auto-detect the best PyTorch device across RTX 5070 (CUDA) and M5 (MPS)."""
    try:
        import torch  # type: ignore
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class StemPaths:
    mix: Path
    vocals: Path | None = None
    drums: Path | None = None
    bass: Path | None = None
    guitar: Path | None = None
    other: Path | None = None


class StemSeparator:
    """Separate a dense stereo mix into clean stems for multi-track AMT."""

    def __init__(
        self,
        model_name: str = "htdemucs_6s.yaml",
        output_dir: str | Path = "cache/stems",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.device = device or detect_compute_device()

    def separate(self, audio_path: str | Path) -> StemPaths:
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Audio file not found: {src}")

        try:
            from audio_separator.separator import Separator  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "audio-separator is not installed. Run `uv pip install -e '.[audio]'` "
                "(and PyTorch CUDA 12.8 on RTX 5070, or standard PyTorch on Apple M5)."
            ) from exc

        target_dir = self.output_dir / src.stem
        target_dir.mkdir(parents=True, exist_ok=True)

        separator = Separator(output_dir=str(target_dir))
        separator.load_model(model_filename=self.model_name)
        produced = [target_dir / Path(p).name for p in separator.separate(str(src))]

        stems = StemPaths(mix=src)
        for path in produced:
            lower = path.name.lower()
            if "vocal" in lower:
                stems.vocals = path
            elif "drum" in lower:
                stems.drums = path
            elif "bass" in lower:
                stems.bass = path
            elif "guitar" in lower:
                stems.guitar = path
            elif "other" in lower:
                stems.other = path
        return stems
