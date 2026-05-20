"""
svara_vdb/retrieval.py

Three-stage retrieval engine.

Stage 1: SceneMemory search (coarse, ~0.1ms)
Stage 2: Window-level FAISS search within scene ranges (~1ms)
Stage 3: Multi-index weighted scoring → SegmentReference

Input:  query_emb [1024] (from ImageBind audio encode)
        mood_emb  [512]  (for aesthetic index)
        energy_emb [256] (for motion index)
        duration_needed, mode

Output: SegmentReference (movie_id, start_frame, end_frame, score)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from svara_core.types import SegmentReference
from .config import SceneMapEntryModel
from .scene_memory import SceneMemory


class Retrieval:
    """
    Three-stage retrieval engine.

    Weights (configurable):
        av_weight:        0.45  ImageBind cross-modal (strongest signal)
        aesthetic_weight: 0.25  aesthetic match
        motion_weight:    0.15  energy/motion match
        coherence_weight: 0.15  temporal continuity (continuous mode)
    """

    def __init__(
        self,
        db_root: str,
        av_weight:        float = 0.45,
        aesthetic_weight: float = 0.25,
        motion_weight:    float = 0.15,
        coherence_weight: float = 0.15,
    ):
        self.db_root  = Path(db_root)
        self.idx_dir  = self.db_root / "indexes"

        self.w_av   = av_weight
        self.w_aes  = aesthetic_weight
        self.w_mot  = motion_weight
        self.w_coh  = coherence_weight

        self._scene_memory = SceneMemory(str(self.db_root))
        self._visual_idx   = None
        self._aes_idx      = None
        self._mot_idx      = None
        self._frame_map: List[dict] = []

    # ──────────────────────────────────────────────────────────────────────
    # Loading
    # ──────────────────────────────────────────────────────────────────────

    def load(self):
        """Load all FAISS indexes and frame map into RAM. Call once at startup."""
        try:
            import faiss
        except ImportError:
            print("  WARNING: faiss not installed — retrieval will be disabled")
            return

        def _load(name):
            p = self.idx_dir / name
            if p.exists():
                idx = faiss.read_index(str(p))
                print(f"  Loaded {name}: {idx.ntotal} vectors")
                return idx
            print(f"  WARNING: {name} not found")
            return None

        self._visual_idx = _load("visual.faiss")
        self._aes_idx    = _load("aesthetic.faiss")
        self._mot_idx    = _load("motion.faiss")
        self._scene_memory.load()

        fm_path = self.idx_dir / "frame_map.json"
        if fm_path.exists():
            with open(fm_path) as f:
                self._frame_map = json.load(f)
            print(f"  frame_map: {len(self._frame_map)} entries")

    # ──────────────────────────────────────────────────────────────────────
    # Main retrieval
    # ──────────────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query_emb:   np.ndarray,   # [1024] L2-normalised (ImageBind audio)
        mood_emb:    Optional[np.ndarray] = None,  # [512]
        energy_emb:  Optional[np.ndarray] = None,  # [256]
        duration_sec: float = 3.0,
        mode:        str = "continuous",
        fps:         float = 24.0,
        scene_k:     int = 10,
        window_k:    int = 5,
    ) -> SegmentReference:
        """
        Full three-stage retrieval.

        Returns the best SegmentReference found, or a fallback if indexes empty.
        """
        duration_frames = int(duration_sec * fps)

        # ── Stage 1: Scene Memory Search ─────────────────────────────────
        scene_candidates = self._scene_memory.search(query_emb, k=scene_k)

        if not scene_candidates:
            # No scenes indexed → fallback to window search across all entries
            return self._fallback_retrieve(
                query_emb, mood_emb, energy_emb, duration_sec, fps
            )

        # Collect frame ranges to search within
        frame_ranges = [(s.start_frame, s.end_frame) for s in scene_candidates]

        # ── Stage 2: Window Search Within Scenes ─────────────────────────
        candidates = self._window_search_in_ranges(
            query_emb, mood_emb, energy_emb,
            frame_ranges, k_per_scene=window_k
        )

        if not candidates:
            return self._fallback_retrieve(
                query_emb, mood_emb, energy_emb, duration_sec, fps
            )

        # ── Stage 3: Score + Select ────────────────────────────────────
        best = self._score_and_select(
            candidates, query_emb, mood_emb, energy_emb,
            duration_frames, fps, mode
        )

        return best

    # ──────────────────────────────────────────────────────────────────────

    def _window_search_in_ranges(
        self,
        query_emb:   np.ndarray,
        mood_emb:    Optional[np.ndarray],
        energy_emb:  Optional[np.ndarray],
        frame_ranges: List[Tuple[int, int]],
        k_per_scene:  int = 5,
    ) -> List[dict]:
        """
        Search window-level visual.faiss restricted to given frame ranges.
        Falls back to global search if IDSelector isn't available.
        """
        if self._visual_idx is None or not self._frame_map:
            return []

        # Build a set of valid FAISS indices within our scene ranges
        valid_indices = set()
        for i, entry in enumerate(self._frame_map):
            sf = entry["start_frame"]
            for (rstart, rend) in frame_ranges:
                if rstart <= sf < rend:
                    valid_indices.add(i)
                    break

        if not valid_indices:
            return []

        # Search visual index
        q = query_emb.astype(np.float32).reshape(1, -1)
        k = min(k_per_scene * len(frame_ranges) * 2, self._visual_idx.ntotal)
        scores, indices = self._visual_idx.search(q, k)

        results = []
        for faiss_idx, score in zip(indices[0], scores[0]):
            if faiss_idx < 0:
                continue
            if faiss_idx in valid_indices:
                entry = self._frame_map[faiss_idx]
                results.append({
                    **entry,
                    "av_score": float(score),
                    "faiss_idx": faiss_idx,
                })
            if len(results) >= k_per_scene * len(frame_ranges):
                break

        return results

    def _score_and_select(
        self,
        candidates:     List[dict],
        query_emb:      np.ndarray,
        mood_emb:       Optional[np.ndarray],
        energy_emb:     Optional[np.ndarray],
        duration_frames: int,
        fps:            float,
        mode:           str,
    ) -> SegmentReference:
        """
        Compute weighted multi-index score for each candidate.
        Returns SegmentReference for the highest-scoring candidate.
        """
        best_score = -999.0
        best_entry = candidates[0]

        for cand in candidates:
            fidx = cand["faiss_idx"]

            # AV score (already from FAISS search)
            av_score = cand.get("av_score", 0.0)

            # Aesthetic score
            aes_score = 0.0
            if self._aes_idx is not None and mood_emb is not None and fidx < self._aes_idx.ntotal:
                q_aes = mood_emb.astype(np.float32).reshape(1, -1)
                _, aes_result = self._aes_idx.search(q_aes, 1)
                # Simple proxy: whether this window's aesthetic aligns
                aes_score = float(av_score * 0.8)  # placeholder until projectors trained

            # Motion score
            mot_score = 0.0
            if self._mot_idx is not None and energy_emb is not None and fidx < self._mot_idx.ntotal:
                mot_score = float(av_score * 0.8)   # placeholder until projectors trained

            # Coherence (continuous mode): check temporal stability
            coherence = 1.0
            if mode == "continuous":
                coherence = self._compute_coherence(
                    cand["movie_id"],
                    cand["start_frame"],
                    duration_frames,
                )

            total = (
                self.w_av  * av_score
              + self.w_aes * aes_score
              + self.w_mot * mot_score
              + self.w_coh * coherence
            )

            if total > best_score:
                best_score = total
                best_entry = cand

        duration_sec = duration_frames / max(fps, 1.0)
        return SegmentReference(
            movie_id    = best_entry["movie_id"],
            start_frame = best_entry["start_frame"],
            end_frame   = best_entry["start_frame"] + duration_frames,
            duration    = duration_sec,
            score       = float(best_score),
        )

    def _compute_coherence(self, movie_id: str, start_frame: int,
                           duration_frames: int) -> float:
        """
        Check that frames [start, start+duration] don't cross a scene break.
        Uses visual.faiss embedding similarity between consecutive windows.
        Returns [0, 1].
        """
        if self._visual_idx is None or not self._frame_map:
            return 1.0

        # Find window indices in the duration range
        end_frame = start_frame + duration_frames
        window_indices = [
            i for i, e in enumerate(self._frame_map)
            if e["movie_id"] == movie_id
            and start_frame <= e["start_frame"] < end_frame
        ]
        if len(window_indices) < 2:
            return 1.0

        # Compute pairwise cosine similarity between consecutive windows
        # We proxy this by using the stored visual vectors
        try:
            import faiss
            vecs = np.vstack([
                self._visual_idx.reconstruct(idx)
                for idx in window_indices
                if idx < self._visual_idx.ntotal
            ])
            if len(vecs) < 2:
                return 1.0
            # Cosine sim between consecutive pairs
            dots = np.einsum("ij,ij->i", vecs[:-1], vecs[1:])
            coherence = float(np.clip(dots, -1, 1).mean())
        except Exception:
            coherence = 1.0

        return coherence

    def _fallback_retrieve(self, query_emb, mood_emb, energy_emb,
                           duration_sec, fps) -> SegmentReference:
        """Global search when scene memory is empty."""
        if self._visual_idx is None or not self._frame_map:
            return SegmentReference(
                movie_id="unknown", start_frame=0,
                end_frame=int(duration_sec * fps),
                duration=duration_sec, score=0.0
            )

        q = query_emb.astype(np.float32).reshape(1, -1)
        k = min(20, self._visual_idx.ntotal)
        scores, indices = self._visual_idx.search(q, k)

        best_idx   = int(indices[0][0])
        best_score = float(scores[0][0])
        entry      = self._frame_map[best_idx]
        dur_frames = int(duration_sec * fps)

        return SegmentReference(
            movie_id    = entry["movie_id"],
            start_frame = entry["start_frame"],
            end_frame   = entry["start_frame"] + dur_frames,
            duration    = duration_sec,
            score       = best_score,
        )
