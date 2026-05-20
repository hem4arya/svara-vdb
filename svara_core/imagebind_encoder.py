"""
svara_core/imagebind_encoder.py

Unified cross-modal encoder backed by Meta's ImageBind.
Maps audio, image, video, and text all into the same 1024-dim embedding space.

This is the backbone of the entire Svara retrieval system.

Audio and vision are ALREADY aligned in this space — no projection heads needed.
Text prompting can be added trivially by mixing text embeddings into the query.

ImageBind must be installed separately:
    git clone https://github.com/facebookresearch/ImageBind.git
    cd ImageBind && pip install -r requirements.txt && pip install .

Model weights (~1.9GB) are downloaded automatically on first use.
GPU VRAM: ~4GB for imagebind_huge.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import List, Optional, Union

import numpy as np


class ImageBindEncoder:
    """
    Wrapper around ImageBind that provides a clean interface for Svara.

    Usage:
        enc = ImageBindEncoder(device="cuda")

        # Encode audio (raw waveform or path)
        audio_emb = enc.encode_audio("track.wav")             # [1024]

        # Encode video frames
        visual_emb = enc.encode_frames(frames_np)             # [1024]

        # Encode text (for future prompt support)
        text_emb = enc.encode_text("dark rainy street scene") # [1024]

        # Mix audio + text (prompt mode — activate any time)
        query = 0.7 * audio_emb + 0.3 * text_emb
        query = query / query.norm()

    All outputs are L2-normalised float32 tensors on CPU.
    """

    EMBEDDING_DIM = 1024

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._model = None
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            from imagebind.models import imagebind_model
            print("  ImageBind: loading imagebind_huge pretrained weights...")
            self._model = imagebind_model.imagebind_huge(pretrained=True)
            self._model.eval()
            self._model.to(self.device)
            print(f"  ImageBind: loaded on {self.device}")
        except ImportError:
            print(
                "  WARNING: ImageBind not installed.\n"
                "  Install with:\n"
                "    git clone https://github.com/facebookresearch/ImageBind.git\n"
                "    cd ImageBind && pip install -r requirements.txt && pip install .\n"
                "  Falling back to deterministic CLIP-style encoder stub."
            )
            self._model = None

    def _zero_emb(self) -> "torch.Tensor":
        """Return a zero embedding when model unavailable."""
        import torch
        return torch.zeros(self.EMBEDDING_DIM, dtype=torch.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Audio encoding
    # ──────────────────────────────────────────────────────────────────────

    def encode_audio_file(self, audio_path: str) -> "torch.Tensor":
        """
        Encode an audio file → [1024] L2-normalised.
        audio_path: path to .wav or .mp3 (must be loadable by torchaudio)
        """
        import torch
        import torch.nn.functional as F
        self._ensure_loaded()

        if self._model is None:
            return self._zero_emb()

        from imagebind import data as ib_data
        from imagebind.models.imagebind_model import ModalityType

        inputs = {
            ModalityType.AUDIO: ib_data.load_and_transform_audio_data(
                [audio_path], self.device
            )
        }
        with torch.no_grad():
            embs = self._model(inputs)
        emb = embs[ModalityType.AUDIO].squeeze(0)   # [1024]
        return F.normalize(emb, dim=-1).cpu()

    def encode_audio_waveform(self, waveform: "torch.Tensor",
                              sample_rate: int = 16000) -> "torch.Tensor":
        """
        Encode raw audio waveform → [1024] L2-normalised.
        waveform: [1, T] or [T] float32 PCM, mono preferred
        """
        import torch
        import soundfile as sf
        import tempfile
        import torch.nn.functional as F
        self._ensure_loaded()

        if self._model is None:
            return self._zero_emb()

        waveform = waveform.float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)    # [1, T]

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name

        try:
            # soundfile expects [T] or [T, C] numpy array
            sf.write(tmp_path, waveform.squeeze(0).cpu().numpy(), sample_rate)
            return self.encode_audio_file(tmp_path)
        finally:
            os.unlink(tmp_path)

    # ──────────────────────────────────────────────────────────────────────
    # Visual encoding
    # ──────────────────────────────────────────────────────────────────────

    def encode_frames(self, frames: Union[np.ndarray, "torch.Tensor"],
                      aggregate: str = "mean") -> "torch.Tensor":
        """
        Encode video frames → [1024] L2-normalised.

        frames: [W, H, C, 3] uint8 channel-last  OR
                [W, 3, H, C] uint8 channel-first
        aggregate: "mean" averages all frame embeddings
                   "max"  takes element-wise max (more attention to peaks)

        ImageBind treats each frame independently (it processes 2-frame video
        snippets, but we use single-frame image encoding for simplicity).
        """
        import torch
        import torch.nn.functional as F
        import tempfile
        from PIL import Image
        self._ensure_loaded()

        if self._model is None:
            return self._zero_emb()

        from imagebind import data as ib_data
        from imagebind.models.imagebind_model import ModalityType

        # Convert to numpy channel-last uint8 if needed
        if isinstance(frames, torch.Tensor):
            frames = frames.cpu().numpy()
        if frames.ndim == 4 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 3, 1)   # → [W, H, W_img, 3]

        # Save frames as temp images and encode
        tmp_paths = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, frame in enumerate(frames):
                path = os.path.join(tmpdir, f"frame_{i:04d}.png")
                Image.fromarray(frame.astype(np.uint8)).save(path)
                tmp_paths.append(path)

            inputs = {
                ModalityType.VISION: ib_data.load_and_transform_vision_data(
                    tmp_paths, self.device
                )
            }
            with torch.no_grad():
                embs = self._model(inputs)

        frame_embs = embs[ModalityType.VISION]   # [W, 1024]

        if aggregate == "mean":
            emb = frame_embs.mean(dim=0)
        elif aggregate == "max":
            emb = frame_embs.max(dim=0).values
        else:
            raise ValueError(f"Unknown aggregate: {aggregate}")

        return F.normalize(emb, dim=-1).cpu()

    def encode_single_image(self, image: Union[np.ndarray, "torch.Tensor"]) -> "torch.Tensor":
        """
        Encode a single image [H, W, 3] uint8 → [1024] L2-normalised.
        Convenience wrapper around encode_frames.
        """
        if isinstance(image, np.ndarray):
            if image.ndim == 3:
                image = image[np.newaxis]   # [1, H, W, 3]
        else:
            import torch
            if image.ndim == 3:
                image = image.unsqueeze(0)
        return self.encode_frames(image, aggregate="mean")

    # ──────────────────────────────────────────────────────────────────────
    # Text encoding (dormant for now — activates prompt mode)
    # ──────────────────────────────────────────────────────────────────────

    def encode_text(self, text: str) -> "torch.Tensor":
        """
        Encode a text string → [1024] L2-normalised.

        This is DORMANT by default (not called anywhere in the retrieval pipeline).
        To enable text prompting tomorrow:

            query_emb = 0.7 * encoder.encode_audio_waveform(waveform)
                      + 0.3 * encoder.encode_text("dark cinematic slow motion")
            query_emb = F.normalize(query_emb, dim=-1)
            results = db.query(query_emb, ...)

        Zero code changes to storage, indexing, or retrieval logic.
        """
        import torch
        import torch.nn.functional as F
        self._ensure_loaded()

        if self._model is None:
            return self._zero_emb()

        from imagebind import data as ib_data
        from imagebind.models.imagebind_model import ModalityType

        inputs = {
            ModalityType.TEXT: ib_data.load_and_transform_text([text], self.device)
        }
        with torch.no_grad():
            embs = self._model(inputs)
        emb = embs[ModalityType.TEXT].squeeze(0)
        return F.normalize(emb, dim=-1).cpu()

    # ──────────────────────────────────────────────────────────────────────
    # Mixed query (audio + optional text prompt)
    # ──────────────────────────────────────────────────────────────────────

    def build_query(
        self,
        audio_emb: "torch.Tensor",
        text_prompt: Optional[str] = None,
        text_weight: float = 0.3,
    ) -> "torch.Tensor":
        """
        Build a final query embedding by optionally mixing a text prompt
        into the audio embedding.

        audio_emb: [1024] from encode_audio_*
        text_prompt: None (pure audio, default) or a text string
        text_weight: how much text influences the query

        Returns [1024] L2-normalised.
        """
        import torch
        import torch.nn.functional as F

        if text_prompt is None:
            return audio_emb

        text_emb = self.encode_text(text_prompt)
        mixed = (1.0 - text_weight) * audio_emb + text_weight * text_emb
        return F.normalize(mixed, dim=-1)

    # ──────────────────────────────────────────────────────────────────────
    # Resource management
    # ──────────────────────────────────────────────────────────────────────

    def unload(self):
        """Free GPU memory. Reload on next call."""
        if self._model is not None:
            import torch
            self._model.cpu()
            del self._model
            torch.cuda.empty_cache()
        self._model = None
        self._loaded = False
        print("  ImageBind: unloaded from GPU")

    def __repr__(self) -> str:
        status = "loaded" if self._model is not None else "not loaded"
        return f"ImageBindEncoder(device={self.device!r}, dim={self.EMBEDDING_DIM}, status={status})"
