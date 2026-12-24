"""Voice / music separation with Demucs (optional dependency: ``pip install vodscrub[separate]``)."""

from __future__ import annotations

import numpy as np


class Separator:
    """Keeps the "vocals" stem (your voice) and drops drums, bass and other instruments."""

    def __init__(self, model: str = "htdemucs", device: str = "auto"):
        try:
            import torch
            from demucs.api import Separator as DemucsSeparator
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise SystemExit("`--mode separate` needs Demucs: pip install 'vodscrub[separate]'") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self._torch = torch
        self._sep = DemucsSeparator(model=model, device=device, progress=False)
        self.samplerate: int = self._sep.samplerate

    def vocals(self, audio: np.ndarray) -> np.ndarray:
        """audio: float32 (n, 2) at ``self.samplerate`` -> vocals stem, same shape."""
        if len(audio) == 0:
            return audio
        wav = self._torch.from_numpy(np.ascontiguousarray(audio.T))
        _, stems = self._sep.separate_tensor(wav, self.samplerate)
        out = stems["vocals"].cpu().numpy().T.astype(np.float32)
        return out[: len(audio)]
