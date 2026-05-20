"""
svara_vdb/config.py

Pydantic v2 models for all on-disk configuration and metadata files.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field
import time


class MovieMeta(BaseModel):
    """Stored as movies/{movie_id}/meta.json"""
    movie_id:            str
    title:               str
    source_file:         str
    fps:                 float
    total_frames:        int
    duration_sec:        float
    resolution:          List[int]           # [H, W] after resize
    original_resolution: List[int]           # [H, W] original
    vae_model:           str = "stabilityai/sd-vae-ft-mse"
    latent_scale_factor: float = 0.18215
    has_latents:         bool = False
    has_pixels:          bool = False
    has_scene_index:     bool = False
    has_window_index:    bool = False
    has_narrative:       bool = False
    ingest_timestamp:    str = Field(default_factory=lambda: str(time.time()))


class DatabaseConfig(BaseModel):
    """Stored as db_config.json at db root."""
    version:               str = "2.0"
    # Sliding window params
    window_size_frames:    int = 12     # 0.5s at 24fps
    window_stride_frames:  int = 6      # 0.25s stride
    # Model choices
    imagebind_model:       str = "imagebind_huge"
    vae_model:             str = "stabilityai/sd-vae-ft-mse"
    # Embedding dimensions
    imagebind_dim:         int = 1024   # unified space: audio+vision+text
    aesthetic_dim:         int = 512    # Lab hist + luma + FFT
    motion_dim:            int = 256    # RAFT optical flow + PCA
    dialogue_dim:          int = 384    # SBERT sentence embeddings
    face_dim:              int = 512    # ArcFace embeddings
    # FAISS index params
    scene_nlist:           int = 256
    visual_nlist:          int = 2048
    aesthetic_nlist:       int = 1024
    motion_nlist:          int = 1024
    dialogue_nlist:        int = 256
    # Registry
    movies:                List[str] = Field(default_factory=list)
    total_window_entries:  int = 0
    total_scene_entries:   int = 0
    created:               str = Field(default_factory=lambda: str(time.time()))
    last_updated:          str = Field(default_factory=lambda: str(time.time()))


class FrameMapEntryModel(BaseModel):
    """One entry in frame_map.json. Maps FAISS int → temporal location."""
    movie_id:              str
    start_frame:           int
    end_frame:             int
    mean_motion_magnitude: float
    dominant_luma:         float


class SceneMapEntryModel(BaseModel):
    """One entry in scene_map.json. Maps scene FAISS int → scene metadata."""
    movie_id:       str
    start_frame:    int
    end_frame:      int
    narrative_pos:  float           # [0.0, 1.0]
    duration_sec:   float
    characters:     List[str] = Field(default_factory=list)


class DialogueMapEntryModel(BaseModel):
    """One entry in dialogue_map.json. Maps dialogue FAISS int → dialogue block."""
    movie_id:    str
    speaker:     str
    addressee:   str
    text:        str
    start_ms:    int
    end_ms:      int
    start_frame: int
    end_frame:   int
    sentiment:   str = "unknown"


class CharacterModel(BaseModel):
    """Stored inside character_graph.json."""
    name:            str
    face_embedding:  Optional[List[float]] = None   # ArcFace [512]
    voice_embedding: Optional[List[float]] = None   # x-vector [512]
    appears_at:      List[List[int]] = Field(default_factory=list)  # [[start_ms, end_ms]]
    narrative_role:  str = "unknown"


class RelationshipModel(BaseModel):
    """Edge in the character graph."""
    from_character: str
    to_character:   str
    type:           str           # e.g. "controlling_mentor", "romantic_volatile"
    sentiment:      str           # e.g. "tense_dominant", "charged_unstable"
    intensity:      float = 0.5   # [0..1]
    key_frames:     List[int] = Field(default_factory=list)


class CharacterGraphModel(BaseModel):
    """Stored as movies/{movie_id}/character_graph.json"""
    movie_id:      str
    characters:    List[CharacterModel] = Field(default_factory=list)
    relationships: List[RelationshipModel] = Field(default_factory=list)
