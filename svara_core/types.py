"""
svara_core/types.py

All shared dataclasses and Pydantic models for the Svara system.
These types flow between the database and the future editor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Core retrieval result — the only thing the database delivers
# ---------------------------------------------------------------------------

@dataclass
class SegmentReference:
    """
    A pointer into a stored movie. Contains NO pixel data.
    The GPU Streaming Bridge (future editor) turns this into frames.
    """
    movie_id:    str
    start_frame: int
    end_frame:   int
    duration:    float      # seconds
    score:       float      # retrieval confidence [0..1]

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    def __repr__(self) -> str:
        return (
            f"SegmentReference({self.movie_id!r}, "
            f"frames={self.start_frame}–{self.end_frame}, "
            f"dur={self.duration:.2f}s, score={self.score:.3f})"
        )


# ---------------------------------------------------------------------------
# Index map entries — what FAISS integer indices point to
# ---------------------------------------------------------------------------

@dataclass
class FrameMapEntry:
    """Window-level entry. One per 0.5s sliding window."""
    movie_id:              str
    start_frame:           int
    end_frame:             int
    mean_motion_magnitude: float  # mean optical flow magnitude across window
    dominant_luma:         float  # mean L-channel luminance [0..1]


@dataclass
class SceneEntry:
    """Scene-level entry. One per detected scene (~100-300 per film)."""
    movie_id:       str
    start_frame:    int
    end_frame:      int
    narrative_pos:  float   # position in film [0.0 = opening, 1.0 = end]
    duration_sec:   float
    # characters present (populated during narrative ingest)
    characters:     List[str] = field(default_factory=list)


@dataclass
class DialogueEntry:
    """One dialogue block (a contiguous speech segment by one speaker)."""
    movie_id:    str
    speaker:     str          # character name e.g. "Tyler Durden"
    addressee:   str          # who they are speaking to (may be "unknown")
    text:        str          # raw dialogue text
    start_ms:    int          # millisecond timestamp in movie
    end_ms:      int
    sentiment:   str          # "tense", "warm", "hostile", "fearful", etc.
    start_frame: int          # corresponding video frame
    end_frame:   int


# ---------------------------------------------------------------------------
# Character relationship graph types
# ---------------------------------------------------------------------------

@dataclass
class Character:
    name:           str
    face_embedding: Optional[List[float]]   # ArcFace [512], None until face_id runs
    voice_embedding: Optional[List[float]]  # x-vector [512], None until diarization
    appears_at:     List[List[int]]         # [[start_ms, end_ms], ...] ranges
    narrative_role: str                     # "protagonist", "antagonist", etc.


@dataclass
class Relationship:
    from_character: str
    to_character:   str
    type:           str      # "controlling_mentor", "romantic_volatile", etc.
    sentiment:      str      # "tense_dominant", "charged_unstable", etc.
    intensity:      float    # [0..1]
    key_frames:     List[int]  # frame numbers of peak relationship moments


# ---------------------------------------------------------------------------
# Audio latent — what the audio encoder produces
# Used by: database retrieval, future editor beat-reactive shaders
# ---------------------------------------------------------------------------

@dataclass
class PhonkLatent:
    """
    Structured latent representation of an audio segment.
    All vectors are L2-normalised and live in spaces aligned with the video indexes.
    """
    # Primary query vector — ImageBind unified space [1024]
    # audio and video are ALREADY aligned here — no training needed
    imagebind_emb:  "torch.Tensor"   # [1024] float32

    # Secondary query vectors — for aesthetic and motion indexes
    # These come from lightweight projection heads (bootstrapped or trained)
    mood_emb:       "torch.Tensor"   # [512]  → queries aesthetic.faiss
    energy_emb:     "torch.Tensor"   # [256]  → queries motion.faiss

    # Editorial signals
    transients:     List[float]      # beat timestamps in seconds within segment
    bpm:            float            # estimated tempo
    rms:            float            # overall energy level [0..1]
    duration:       float            # segment length in seconds


# ---------------------------------------------------------------------------
# Retrieval query params
# ---------------------------------------------------------------------------

@dataclass
class RetrievalQuery:
    latent:          PhonkLatent
    duration_needed: float              # seconds to retrieve
    mode:            str = "continuous" # "continuous" | "montage"
    # optional: character context from current edit
    preferred_characters: List[str] = field(default_factory=list)
    avoid_characters:     List[str] = field(default_factory=list)
