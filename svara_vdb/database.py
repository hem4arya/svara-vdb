"""
svara_vdb/database.py

SvaraDatabase — the main public interface.

Usage:
    db = SvaraDatabase("/mnt/new-volume/CLEAN/VDB/svara_db")

    # Ingest a movie
    db.ingest("blade_runner_2049.mp4", subtitle_path="blade_runner.srt")

    # Query with audio
    import torchaudio
    waveform, sr = torchaudio.load("phonk_segment.wav")
    result = db.query_audio(waveform, sr, duration=3.0, mode="montage")
    print(result)  # SegmentReference(movie_id='blade_runner_2049', ...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from svara_core.types import SegmentReference
from svara_core.imagebind_encoder import ImageBindEncoder
from .config import DatabaseConfig
from .ingest import Ingester
from .retrieval import Retrieval


class SvaraDatabase:
    """
    Public API for the Svara Video Database.

    Lifecycle:
        db = SvaraDatabase(db_root)
        db.load()                    # load indexes into RAM (call once)
        db.ingest("film.mp4")        # add a movie
        ref = db.query_audio(waveform, sr, duration=3.0)
        db.close()
    """

    def __init__(self, db_root: str, device: str = "cpu"):
        self.db_root  = Path(db_root)
        self.device   = device
        self._encoder: Optional[ImageBindEncoder] = None
        self._retrieval: Optional[Retrieval] = None
        self._loaded  = False

        self.db_root.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────────

    def load(self):
        """
        Load all indexes into RAM. Call once before querying.
        (~10–20ms, a few hundred MB RAM for a large library.)
        """
        if self._loaded:
            return
        self._retrieval = Retrieval(str(self.db_root))
        self._retrieval.load()
        self._loaded = True
        print(f"SvaraDatabase: loaded ({self.db_root})")

    def close(self):
        """Release GPU memory held by the encoder."""
        if self._encoder is not None:
            self._encoder.unload()
            self._encoder = None
        self._loaded = False

    # ──────────────────────────────────────────────────────────────────────
    # Ingest
    # ──────────────────────────────────────────────────────────────────────

    def ingest(
        self,
        video_path: str,
        movie_id: Optional[str] = None,
        subtitle_path: Optional[str] = None,
        skip_narrative: bool = False,
    ):
        """
        Add a movie to the database.

        video_path:     path to MP4/MKV/etc.
        movie_id:       unique key (defaults to filename stem)
        subtitle_path:  optional .srt file (primary transcript source)
        skip_narrative: set True to skip WhisperX/face-ID/relation extraction
        """
        ingester = Ingester(str(self.db_root), device=self.device)
        ingester.ingest(video_path, movie_id=movie_id,
                        subtitle_path=subtitle_path,
                        skip_narrative=skip_narrative)
        # Reload indexes to include new movie
        self._loaded = False
        self.load()

    # ──────────────────────────────────────────────────────────────────────
    # Query — audio only (primary interface)
    # ──────────────────────────────────────────────────────────────────────

    def query_audio(
        self,
        waveform: "torch.Tensor",     # [1, T] or [T] float32 PCM
        sample_rate: int = 16000,
        duration: float = 3.0,
        mode: str = "continuous",     # "continuous" | "montage"
        text_prompt: Optional[str] = None,    # future: activate prompting
        text_weight: float = 0.3,
    ) -> SegmentReference:
        """
        Main query interface.

        audio_waveform → ImageBind embedding → 3-stage retrieval → SegmentReference

        text_prompt: optional. Mixes a text embedding into the audio query.
                     All math — no new indexes, no new models.
                     Example: text_prompt="dark rainy street"
        """
        if not self._loaded:
            self.load()

        enc = self._get_encoder()

        # Encode audio → [1024]
        query_emb = enc.encode_audio_waveform(waveform, sample_rate)

        # Optionally mix text (text_prompt mode)
        if text_prompt:
            query_emb = enc.build_query(query_emb, text_prompt, text_weight)

        query_np = query_emb.numpy()

        # Bootstrap mood/energy embeddings (zeros until projectors trained)
        mood_emb   = np.zeros(512,  dtype=np.float32)
        energy_emb = np.zeros(256,  dtype=np.float32)

        result = self._retrieval.retrieve(
            query_emb   = query_np,
            mood_emb    = mood_emb,
            energy_emb  = energy_emb,
            duration_sec = duration,
            mode        = mode,
        )
        return result

    def query_embedding(
        self,
        query_emb: np.ndarray,    # [1024] pre-computed L2-normalised
        duration: float = 3.0,
        mode: str = "continuous",
    ) -> SegmentReference:
        """
        Query with a pre-computed [1024] embedding.
        Use this when you've already encoded audio externally.
        """
        if not self._loaded:
            self.load()
        return self._retrieval.retrieve(
            query_emb   = query_emb,
            duration_sec = duration,
            mode        = mode,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────────────

    def info(self) -> dict:
        """Return summary of indexed content."""
        cfg_path = self.db_root / "db_config.json"
        if cfg_path.exists():
            cfg = DatabaseConfig.model_validate_json(cfg_path.read_text())
            return {
                "movies":          cfg.movies,
                "total_windows":   cfg.total_window_entries,
                "total_scenes":    cfg.total_scene_entries,
                "version":         cfg.version,
                "last_updated":    cfg.last_updated,
            }
        return {"status": "empty — no movies ingested yet"}

    def _get_encoder(self) -> ImageBindEncoder:
        if self._encoder is None:
            self._encoder = ImageBindEncoder(device=self.device)
        return self._encoder

    def __repr__(self) -> str:
        info = self.info()
        n = len(info.get("movies", []))
        return f"SvaraDatabase({self.db_root}, movies={n}, loaded={self._loaded})"
