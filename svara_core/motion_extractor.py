"""
svara_core/motion_extractor.py

Optical flow based motion feature extractor using RAFT (from torchvision).
Output: [256] float32, L2-normalised (after PCA compression).

Pipeline:
    1. Compute dense optical flow between consecutive frame pairs using RAFT-small
    2. Aggregate raw flow statistics per window
    3. Apply fitted IncrementalPCA to compress [N] → [256]
    4. L2-normalise

PCA is fitted on first movie ingest and saved to indexes/motion_pca.pkl.
Subsequent movies reuse it.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional, List

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Summary stats (no RAFT, CPU-only, used when GPU unavailable)
# ──────────────────────────────────────────────────────────────────────────────

def _frame_diff_motion(frames: np.ndarray) -> np.ndarray:
    """
    Cheap motion proxy when RAFT is unavailable (CPU-only mode).
    frames: [W, H, W_img, 3] uint8 channel-last
    Returns: summary stats [N_SUMMARY] float32

    This is the bootstrap mode. Good enough for the motion index until
    RAFT is running properly.
    """
    if frames.ndim == 4 and frames.shape[1] == 3:
        # channel-first → last
        frames = frames.transpose(0, 2, 3, 1)

    W = frames.shape[0]
    diffs = []
    for i in range(W - 1):
        diff = np.abs(
            frames[i].astype(np.float32) - frames[i + 1].astype(np.float32)
        )
        diffs.append(diff.mean())

    if not diffs:
        return np.zeros(32, dtype=np.float32)

    diffs = np.array(diffs, dtype=np.float32)

    # Feature vector from temporal difference statistics
    stats = np.array([
        diffs.mean(),
        diffs.std(),
        diffs.min(),
        diffs.max(),
        np.percentile(diffs, 25),
        np.percentile(diffs, 75),
        np.diff(diffs).mean() if len(diffs) > 1 else 0.0,
        float(np.argmax(diffs)) / max(len(diffs), 1),
    ], dtype=np.float32)

    return stats   # [8] raw — will be padded / PCA'd later


class MotionExtractor:
    """
    Computes motion features for a window of frames.

    Modes:
        - RAFT mode (preferred): uses torchvision RAFT-small on GPU
          → produces [256] feature via PCA on full flow fields
        - Bootstrap mode (CPU fallback): uses frame difference statistics
          → produces [256] feature via repetition + PCA of simpler stats

    Usage:
        extractor = MotionExtractor(pca_path=".../indexes/motion_pca.pkl")
        vec = extractor(frames)   # [256] float32

    PCA fitting (during first ingest):
        extractor.fit_pca(all_raw_features, save_path=...)
    """

    def __init__(self, pca_path: Optional[str] = None, device: str = "cpu"):
        self.device  = device
        self.pca     = None
        self._raft   = None
        self._raft_loaded = False

        if pca_path and Path(pca_path).exists():
            with open(pca_path, "rb") as f:
                self.pca = pickle.load(f)
            print(f"  MotionExtractor: loaded PCA from {pca_path}")

    def _try_load_raft(self):
        """Lazy-load RAFT-small. Falls back gracefully to bootstrap mode."""
        if self._raft_loaded:
            return
        self._raft_loaded = True
        try:
            import torch
            import torchvision.models.optical_flow as of_models
            weights = of_models.Raft_Small_Weights.DEFAULT
            self._raft = of_models.raft_small(weights=weights)
            self._raft = self._raft.eval().to(self.device)
            print(f"  MotionExtractor: RAFT-small loaded on {self.device}")
        except Exception as e:
            print(f"  MotionExtractor: RAFT unavailable ({e}), using bootstrap mode")
            self._raft = None

    def _compute_raft_flow(self, frames: np.ndarray) -> np.ndarray:
        """
        Run RAFT-small on consecutive frame pairs.
        frames: [W, H, W_img, 3] uint8 channel-last
        Returns: raw flow feature vector (large, before PCA)
        """
        import torch
        import torch.nn.functional as F

        if frames.ndim == 4 and frames.shape[1] == 3:
            frames = frames.transpose(0, 2, 3, 1)

        W, H, W_img, _ = frames.shape
        # RAFT requires dimensions divisible by 8
        H8 = (H // 8) * 8
        W8 = (W_img // 8) * 8

        magnitudes = []
        mean_u = []
        mean_v = []

        for i in range(W - 1):
            f1 = torch.from_numpy(frames[i]).permute(2, 0, 1).float() / 255.0  # [3, H, W]
            f2 = torch.from_numpy(frames[i+1]).permute(2, 0, 1).float() / 255.0

            # Crop to RAFT-compatible size
            f1 = f1[:, :H8, :W8].unsqueeze(0).to(self.device)   # [1, 3, H8, W8]
            f2 = f2[:, :H8, :W8].unsqueeze(0).to(self.device)

            # Normalise to [-1, 1] as RAFT expects
            f1 = f1 * 2.0 - 1.0
            f2 = f2 * 2.0 - 1.0

            with torch.no_grad():
                flow_list = self._raft(f1, f2)
                flow = flow_list[-1].squeeze(0)  # [2, H8, W8]

            flow_np = flow.cpu().numpy()
            mag = np.sqrt(flow_np[0]**2 + flow_np[1]**2)
            magnitudes.append(mag.mean())
            mean_u.append(flow_np[0].mean())
            mean_v.append(flow_np[1].mean())

        mag_arr = np.array(magnitudes, dtype=np.float32)
        u_arr   = np.array(mean_u,     dtype=np.float32)
        v_arr   = np.array(mean_v,     dtype=np.float32)

        # Concatenate summary stats as raw feature
        raw = np.concatenate([mag_arr, u_arr, v_arr,
                               np.diff(mag_arr) if len(mag_arr) > 1 else np.zeros(1)])
        return raw.astype(np.float32)

    def extract_raw(self, frames: np.ndarray) -> np.ndarray:
        """
        Extract raw motion feature (before PCA).
        Used during first ingest to collect training data for PCA fitting.
        """
        self._try_load_raft()

        if self._raft is not None:
            return self._compute_raft_flow(frames)
        else:
            stats = _frame_diff_motion(frames)
            # Pad to a consistent size for PCA fitting
            padded = np.zeros(64, dtype=np.float32)
            padded[:len(stats)] = stats
            return padded

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """
        Full pipeline: frames → [256] L2-normalised motion vector.
        If PCA not yet fitted, returns raw features padded/truncated to [256].
        """
        raw = self.extract_raw(frames)

        if self.pca is not None:
            # Transform using fitted PCA
            vec = self.pca.transform(raw.reshape(1, -1)).flatten()   # [256]
        else:
            # Bootstrap: pad / truncate raw to [256]
            vec = np.zeros(256, dtype=np.float32)
            n = min(len(raw), 256)
            vec[:n] = raw[:n]

        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32)

    def fit_pca(self, raw_features: List[np.ndarray], n_components: int = 256,
                save_path: Optional[str] = None) -> None:
        """
        Fit IncrementalPCA on a list of raw feature vectors.
        Call after first movie ingest with all collected raw features.

        raw_features: list of [D] float32 arrays (all same D from extract_raw)
        """
        from sklearn.decomposition import IncrementalPCA

        X = np.stack(raw_features, axis=0)  # [N, D]
        n_components = min(n_components, X.shape[0] - 1, X.shape[1])

        print(f"  Fitting MotionPCA: {X.shape} → [{n_components}]...")
        self.pca = IncrementalPCA(n_components=n_components)
        self.pca.fit(X)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                pickle.dump(self.pca, f)
            print(f"  MotionPCA saved to {save_path}")

    def transform_raw(self, raw: np.ndarray) -> np.ndarray:
        """
        Apply fitted PCA to an already-computed raw feature vector.
        raw: [D] float32 from extract_raw()
        Returns: [256] L2-normalised float32
        """
        if self.pca is not None:
            vec = self.pca.transform(raw.reshape(1, -1)).flatten()
        else:
            vec = np.zeros(256, dtype=np.float32)
            n = min(len(raw), 256)
            vec[:n] = raw[:n]
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32)

    @property
    def is_pca_fitted(self) -> bool:
        return self.pca is not None
