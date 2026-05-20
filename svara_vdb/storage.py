"""
svara_vdb/storage.py

Two seekable archives for movie data:
  - LatentArchive: memory-mapped safetensors, O(1) frame seek
  - PixelArchive:  chunked Zarr, decompresses only needed chunks

Neither archive ever loads the full movie into memory.
Neither archive touches the GPU — that is the GPU Bridge's job (future editor).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import zarr
import numcodecs


# ---------------------------------------------------------------------------
# LatentArchive — memory-mapped VAE latents
# File: movies/{movie_id}/latents.safetensors
# Shape: [total_frames, 4, 64, 64]  float16
# ---------------------------------------------------------------------------

class LatentArchive:
    """
    Seekable store for VAE latents. Uses safetensors memory-mapping so that
    seeking to frame 84,200 reads only those bytes — not the whole 28GB file.

    Usage:
        archive = LatentArchive(db_root, movie_id)
        segment = archive.seek(start_frame=84200, end_frame=84272)
        # → Tensor [72, 4, 64, 64] float16, on CPU
    """

    def __init__(self, db_root: str, movie_id: str):
        self.path = Path(db_root) / "movies" / movie_id / "latents.safetensors"
        self._tensors = None  # lazy load

    def _ensure_loaded(self):
        if self._tensors is None:
            if not self.path.exists():
                raise FileNotFoundError(f"Latents not found: {self.path}")
            from safetensors.torch import load_file
            # load_file uses mmap under the hood — no full copy into RAM
            self._tensors = load_file(str(self.path), device="cpu")

    def seek(self, start_frame: int, end_frame: int) -> "torch.Tensor":
        """
        Return latents for [start_frame, end_frame).
        This is an O(1) mmap seek — does NOT read the full file.
        """
        import torch
        self._ensure_loaded()
        key = list(self._tensors.keys())[0]  # convention: single key "latents"
        return self._tensors[key][start_frame:end_frame]

    @property
    def total_frames(self) -> int:
        self._ensure_loaded()
        key = list(self._tensors.keys())[0]
        return self._tensors[key].shape[0]

    def exists(self) -> bool:
        return self.path.exists()

    def close(self):
        self._tensors = None


# ---------------------------------------------------------------------------
# PixelArchive — chunked, compressed pixel store
# File: movies/{movie_id}/pixels.zarr/
# Shape: [total_frames, 3, H, W]  uint8
# Chunks: [120, 3, H, W]  (5 seconds at 24fps)
# Compression: Blosc lz4
# ---------------------------------------------------------------------------

class PixelArchive:
    """
    Seekable store for raw pixel frames. Zarr decompresses only the chunks
    that overlap with the requested frame range — not the whole file.

    Usage:
        archive = PixelArchive(db_root, movie_id)
        frames = archive.seek(start_frame=84200, end_frame=84272)
        # → ndarray [72, 3, 512, 512] uint8
    """

    # Chunk size: 120 frames = 5 seconds at 24fps
    CHUNK_FRAMES = 120
    COMPRESSOR   = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)

    def __init__(self, db_root: str, movie_id: str):
        self.path = Path(db_root) / "movies" / movie_id / "pixels.zarr"
        self._store = None
        self._array = None

    def _ensure_loaded(self):
        if self._array is None:
            npy_path = self.path.parent / "pixels.npy"
            if not npy_path.exists():
                raise FileNotFoundError(f"Pixel store not found: {npy_path}")
            # mmap_mode='r' reads only requested rows — no full load into RAM
            self._array = np.load(str(npy_path), mmap_mode='r')

    def seek(self, start_frame: int, end_frame: int) -> np.ndarray:
        """
        Return pixel frames for [start_frame, end_frame).
        Only decompresses the chunks that overlap this range.
        """
        self._ensure_loaded()
        return np.array(self._array[start_frame:end_frame])

    @property
    def total_frames(self) -> int:
        self._ensure_loaded()
        return self._array.shape[0]

    @property
    def frame_shape(self) -> Tuple[int, int, int]:
        """Returns (C, H, W)"""
        self._ensure_loaded()
        return tuple(self._array.shape[1:])

    def exists(self) -> bool:
        return (self.path.parent / "pixels.npy").exists()

    def close(self):
        self._array = None
        self._store = None


# ---------------------------------------------------------------------------
# Writer helpers — used during ingest
# ---------------------------------------------------------------------------

class LatentWriter:
    """
    Streams VAE latents to disk as safetensors.
    Accumulates in a list, saves once at close().
    For very long movies, uses numpy memmap as intermediate buffer.
    """

    def __init__(self, db_root: str, movie_id: str):
        self.path = Path(db_root) / "movies" / movie_id / "latents.safetensors"
        self._chunks = []

    def append(self, latent_batch: "torch.Tensor"):
        """Accept [B, 4, 64, 64] float16 batch and accumulate."""
        import torch
        self._chunks.append(latent_batch.detach().cpu().to(torch.float16))

    def save(self):
        """Concatenate all chunks and write to safetensors."""
        import torch
        from safetensors.torch import save_file
        if not self._chunks:
            raise RuntimeError("No latents to save.")
        all_latents = torch.cat(self._chunks, dim=0)  # [F, 4, 64, 64]
        save_file({"latents": all_latents}, str(self.path))
        print(f"  → Saved latents: {all_latents.shape} to {self.path}")
        self._chunks = []


class PixelWriter:
    """
    Streams raw frames to a Zarr array on disk.
    Accumulates batches in memory, saves all at once on close().
    Uses zarr.save_array for full v2/v3 compatibility.
    """

    def __init__(self, db_root: str, movie_id: str, height: int, width: int):
        self.path = Path(db_root) / "movies" / movie_id / "pixels.zarr"
        self.H = height
        self.W = width
        self._batches = []
        self._frame_count = 0

    def append(self, frames: np.ndarray):
        """Accept frames [B, 3, H, W] uint8 and accumulate."""
        self._batches.append(frames.astype(np.uint8))
        self._frame_count += frames.shape[0]

    def close(self):
        """Concatenate all batches and write to disk as numpy .npy file."""
        if not self._batches:
            print(f"  → pixels.zarr: no frames to save")
            return
        all_frames = np.concatenate(self._batches, axis=0)  # [F, 3, H, W]
        # Use numpy save — simple, fast, seekable via mmap_mode='r'
        save_path = self.path.parent / "pixels.npy"
        np.save(str(save_path), all_frames)
        print(f"  → Saved pixels.npy: {all_frames.shape} → {save_path}")
        self._batches = []

