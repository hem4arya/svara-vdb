"""
svara_core/aesthetic_extractor.py

Hand-crafted aesthetic feature extractor.
No neural network. Pure signal processing on CPU.
Output: [512] float32, L2-normalised.

Breakdown:
    [0:96]   Color histogram in CIE-Lab space (32 bins × 3 channels)
    [96:160] Luminance curve (per-frame mean L, projected to fixed 64 dims)
    [160:512] Texture FFT (radial average of 2D FFT magnitude spectrum)
"""

from __future__ import annotations

import numpy as np
from typing import Optional


def _rgb_to_lab(img_hwc: np.ndarray) -> np.ndarray:
    """
    Convert HWC uint8 RGB image to CIE-Lab.
    Uses a simplified linearisation + D65 white point transform.
    img_hwc: [H, W, 3] uint8
    Returns: [H, W, 3] float32 in Lab space
    """
    # Normalise to [0, 1]
    img = img_hwc.astype(np.float32) / 255.0

    # sRGB → linear RGB
    mask = img > 0.04045
    img[mask]  = ((img[mask] + 0.055) / 1.055) ** 2.4
    img[~mask] = img[~mask] / 12.92

    # Linear RGB → XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = img.reshape(-1, 3) @ M.T
    xyz = xyz.reshape(img.shape)

    # Normalise by D65 white point
    xyz[..., 0] /= 0.95047
    # Y already 1.0
    xyz[..., 2] /= 1.08883

    # XYZ → Lab
    epsilon = 0.008856
    kappa   = 903.3
    mask = xyz > epsilon
    f = np.where(mask, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])

    return np.stack([L, a, b], axis=-1)


def _radial_average(magnitude: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Compute radial average of a 2D FFT magnitude spectrum.
    magnitude: [H, W] float32
    Returns: [n_bins] float32
    """
    H, W = magnitude.shape
    cx, cy = W // 2, H // 2
    y, x = np.ogrid[:H, :W]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    max_r = min(cx, cy)
    bin_edges = np.linspace(0, max_r, n_bins + 1).astype(np.int32)

    result = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        mask = (r >= bin_edges[i]) & (r < bin_edges[i + 1])
        if mask.any():
            result[i] = magnitude[mask].mean()
    return result


class AestheticExtractor:
    """
    Converts a window of video frames into a 512-dim aesthetic vector.

    Input:  frames [W, H, C] OR [W, C, H, W] (uint8, channel-first or last)
            W = number of frames in window (typically 12)

    Output: [512] float32, L2-normalised

    No GPU. No model loading. No dependencies beyond numpy/scipy.
    """

    N_COLOR_BINS  = 32   # per channel → 32*3 = 96
    N_LUMA_PROJ   = 64   # luminance curve projection
    N_FFT_BINS    = 352  # radial FFT bins → total = 96+64+352 = 512

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """
        frames: [W, H, W_img, 3] uint8  channel-last, OR
                [W, 3, H, W_img] uint8  channel-first (will be converted)
        Returns: [512] float32
        """
        # Normalise to [W, H, W_img, 3] uint8 channel-last
        if frames.ndim == 4 and frames.shape[1] == 3:
            # channel-first [W, 3, H, W_img] → [W, H, W_img, 3]
            frames = frames.transpose(0, 2, 3, 1)

        mean_frame = frames.mean(axis=0).astype(np.float32)  # [H, W_img, 3]

        # ── 1. Color Histogram in Lab ─────────────────────────────────────
        lab = _rgb_to_lab(mean_frame.astype(np.uint8))   # [H, W_img, 3]
        color_hist = np.zeros(self.N_COLOR_BINS * 3, dtype=np.float32)
        # L: [0, 100], a: [-128, 127], b: [-128, 127]
        ranges = [(0, 100), (-128, 127), (-128, 127)]
        for ch in range(3):
            h, _ = np.histogram(
                lab[..., ch].flatten(),
                bins=self.N_COLOR_BINS,
                range=ranges[ch],
                density=True,
            )
            color_hist[ch * self.N_COLOR_BINS:(ch + 1) * self.N_COLOR_BINS] = h.astype(np.float32)
        # [96]

        # ── 2. Luminance Curve ───────────────────────────────────────────
        # Per-frame mean L value
        W_frames = frames.shape[0]
        luma_curve = np.zeros(W_frames, dtype=np.float32)
        for i, f in enumerate(frames):
            lab_f = _rgb_to_lab(f)
            luma_curve[i] = lab_f[..., 0].mean() / 100.0   # normalise to [0, 1]

        # Project [W_frames] → [N_LUMA_PROJ] using a fixed DCT-like projection
        if W_frames >= self.N_LUMA_PROJ:
            # Downsample
            indices = np.linspace(0, W_frames - 1, self.N_LUMA_PROJ).astype(np.int32)
            luma_proj = luma_curve[indices]
        else:
            # Upsample with linear interp
            luma_proj = np.interp(
                np.linspace(0, W_frames - 1, self.N_LUMA_PROJ),
                np.arange(W_frames),
                luma_curve,
            ).astype(np.float32)
        # [64]

        # ── 3. Texture FFT ───────────────────────────────────────────────
        gray = (
            0.2989 * mean_frame[..., 0]
            + 0.5870 * mean_frame[..., 1]
            + 0.1140 * mean_frame[..., 2]
        )  # [H, W_img] float32

        fft2d = np.fft.fft2(gray)
        fft_shifted = np.fft.fftshift(fft2d)
        magnitude = np.abs(fft_shifted).astype(np.float32)
        # Log scale for better dynamic range
        magnitude = np.log1p(magnitude)
        texture_vec = _radial_average(magnitude, self.N_FFT_BINS)  # [352]

        # ── 4. Concatenate + L2 Normalise ───────────────────────────────
        vec = np.concatenate([color_hist, luma_proj, texture_vec])  # [512]
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec.astype(np.float32)
