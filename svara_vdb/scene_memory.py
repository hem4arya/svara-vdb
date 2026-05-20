"""
svara_vdb/scene_memory.py

Scene-level memory: the coarse first stage of retrieval.
Analogous to how a human remembers ~100-300 prominent moments from a movie
rather than every individual frame.

Responsibilities:
  - Detect shot boundaries (TransNetV2)
  - Build a scene embedding for each shot:
      [visual_centroid [1024], narrative_pos [1], duration [1]]
  - Build and persist a scene-level FAISS index
  - Query: given audio embedding, return top-K scene candidates

FAISS index type: IndexFlatIP (inner product = cosine sim after L2 norm)
We upgrade to IVF once we have enough movies (>39 * nlist scenes).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import SceneMapEntryModel


class SceneMemory:
    """
    Manages the coarse scene-level FAISS index across all ingested movies.

    At ingest time: add scenes for a movie.
    At query time:  search top-K scenes by audio embedding.

    Lives entirely in CPU RAM (~few MB per 100 movies).
    """

    def __init__(self, db_root: str):
        self.db_root   = Path(db_root)
        self.index_dir = self.db_root / "indexes"
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._faiss_index = None     # loaded lazily
        self._scene_map: List[SceneMapEntryModel] = []   # parallel to FAISS entries

    # ──────────────────────────────────────────────────────────────────────
    # Scene detection
    # ──────────────────────────────────────────────────────────────────────

    def detect_scenes(self, video_path: str,
                      threshold: float = 0.5) -> List[Tuple[int, int]]:
        """
        Detect shot boundaries using TransNetV2.
        Falls back to uniform splitting if TransNetV2 is not installed.

        Returns: list of (start_frame, end_frame) tuples.
        """
        try:
            from transnetv2_pytorch import TransNetV2
            import torch
            model = TransNetV2(device="cpu")
            model.eval()
            scenes = model.detect_scenes(video_path)  # List of (start, end) frame tuples
            print(f"  TransNetV2: detected {len(scenes)} scenes")
            del model
            return [(int(s), int(e)) for s, e in scenes]

        except ImportError:
            print("  TransNetV2 not installed — using uniform scene splitting")
            return self._uniform_split(video_path)

        except Exception as e:
            print(f"  TransNetV2 error ({e}) — using uniform splitting")
            return self._uniform_split(video_path)

    def _uniform_split(self, video_path: str,
                       scene_duration_sec: float = 10.0) -> List[Tuple[int, int]]:
        """
        Fallback: split video into uniform chunks of scene_duration_sec seconds.
        Uses only ffprobe (no GPU needed).
        """
        import subprocess, json as _json
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_streams", video_path],
                capture_output=True, text=True
            )
            info = _json.loads(result.stdout)
            video_stream = next(
                s for s in info["streams"] if s["codec_type"] == "video"
            )
            fps_str = video_stream.get("r_frame_rate", "24/1")
            num, den = fps_str.split("/")
            fps = float(num) / float(den)
            total_frames = int(video_stream.get("nb_frames", 0))
            if total_frames == 0:
                dur = float(video_stream.get("duration", 90 * 60))
                total_frames = int(dur * fps)
        except Exception:
            fps = 24.0
            total_frames = int(90 * 60 * fps)  # assume 90min

        chunk = int(scene_duration_sec * fps)
        scenes = []
        start = 0
        while start < total_frames:
            end = min(start + chunk, total_frames)
            scenes.append((start, end))
            start = end
        return scenes

    # ──────────────────────────────────────────────────────────────────────
    # Building the scene index
    # ──────────────────────────────────────────────────────────────────────

    def add_scenes(
        self,
        movie_id:        str,
        scene_boundaries: List[Tuple[int, int]],
        scene_embeddings: np.ndarray,          # [N_scenes, 1024]
        total_frames:    int,
        fps:             float,
        characters_per_scene: Optional[List[List[str]]] = None,
    ) -> None:
        """
        Add scene embeddings to the in-memory FAISS index.
        Call save() afterwards to persist.

        scene_embeddings: [N_scenes, 1024] float32, L2-normalised
        """
        import faiss

        N = len(scene_boundaries)
        assert scene_embeddings.shape == (N, 1024), (
            f"Expected ({N}, 1024), got {scene_embeddings.shape}"
        )

        # Build entries
        for i, (start_f, end_f) in enumerate(scene_boundaries):
            narrative_pos = (start_f + end_f) / 2.0 / max(total_frames, 1)
            duration_sec  = (end_f - start_f) / max(fps, 1.0)
            chars = characters_per_scene[i] if characters_per_scene else []
            entry = SceneMapEntryModel(
                movie_id      = movie_id,
                start_frame   = start_f,
                end_frame     = end_f,
                narrative_pos = float(narrative_pos),
                duration_sec  = float(duration_sec),
                characters    = chars,
            )
            self._scene_map.append(entry)

        # Add vectors to FAISS index
        self._ensure_index_created(dim=1024)
        vecs = scene_embeddings.astype(np.float32)
        # L2 normalise just in case
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs  = vecs / np.maximum(norms, 1e-8)
        self._faiss_index.add(vecs)

        print(f"  SceneMemory: added {N} scenes for {movie_id!r}. "
              f"Total scenes: {self._faiss_index.ntotal}")

    def _ensure_index_created(self, dim: int = 1024):
        """Lazily create or load the FAISS flat index."""
        import faiss
        if self._faiss_index is not None:
            return

        index_path = self.index_dir / "scenes.faiss"
        if index_path.exists():
            self._faiss_index = faiss.read_index(str(index_path))
            # Load map
            map_path = self.index_dir / "scene_map.json"
            if map_path.exists():
                with open(map_path) as f:
                    raw = json.load(f)
                self._scene_map = [SceneMapEntryModel(**r) for r in raw]
            print(f"  SceneMemory: loaded existing index ({self._faiss_index.ntotal} scenes)")
        else:
            # Start with Flat index (upgrades to IVF when > 39*256 scenes)
            self._faiss_index = faiss.IndexFlatIP(dim)
            print(f"  SceneMemory: created new FlatIP index (dim={dim})")

    # ──────────────────────────────────────────────────────────────────────
    # Query
    # ──────────────────────────────────────────────────────────────────────

    def search(
        self,
        query_emb: np.ndarray,   # [1024] float32, L2-normalised
        k: int = 10,
    ) -> List[SceneMapEntryModel]:
        """
        Search scene index for top-K matching scenes.
        Returns list of SceneMapEntryModel, ordered by similarity descending.
        """
        self._ensure_index_created()

        if self._faiss_index.ntotal == 0:
            return []

        q = query_emb.astype(np.float32).reshape(1, -1)
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-8:
            q = q / q_norm

        k_actual = min(k, self._faiss_index.ntotal)
        scores, indices = self._faiss_index.search(q, k_actual)

        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self._scene_map):
                results.append(self._scene_map[idx])
        return results

    # ──────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────

    def save(self):
        """Persist FAISS index and scene map to disk."""
        import faiss
        if self._faiss_index is None:
            return

        index_path = self.index_dir / "scenes.faiss"
        faiss.write_index(self._faiss_index, str(index_path))

        map_path = self.index_dir / "scene_map.json"
        with open(map_path, "w") as f:
            json.dump([e.model_dump() for e in self._scene_map], f, indent=2)

        print(f"  SceneMemory: saved {self._faiss_index.ntotal} scenes to {index_path}")

    def load(self):
        """Explicitly load index from disk (called at startup)."""
        self._ensure_index_created()
