# RESPONSIBILITY: maps detected faces in video frames to speaker names using ArcFace embeddings
# INPUTS: video path + transcript segments with speaker labels + character graph
# OUTPUTS: character graph updated with face embeddings per named speaker

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np


# ── Constants ──────────────────────────────────────────────────────────────
FACE_MATCH_THRESHOLD   = 0.45   # cosine similarity to consider same identity
SAMPLE_FRAMES_PER_SEG  = 3      # frames to sample per speaker segment for face search
FACE_DET_SIZE          = (640, 640)


def _extract_frame_at_ms(video_path: str, timestamp_ms: int,
                          out_path: str) -> bool:
    """
    Extract a single frame from video at timestamp_ms using ffmpeg.
    Returns True if frame was extracted successfully.
    """
    timestamp_sec = timestamp_ms / 1000.0
    result = subprocess.run([
        "ffmpeg", "-y", "-ss", str(timestamp_sec),
        "-i", video_path, "-frames:v", "1",
        "-q:v", "2", out_path
    ], capture_output=True)
    return Path(out_path).exists() and Path(out_path).stat().st_size > 0


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a / norm_a, b / norm_b))


class FaceIdentifier:
    """
    Maps speaker labels from diarization (SPEAKER_00, SPEAKER_01, ...) to
    character names from the transcript by detecting and comparing faces
    during each speaker's segments.

    Pipeline:
      1. For each named speaker in transcript (e.g. "Tyler Durden"):
         - Sample frames during their speech segments
         - Detect faces → ArcFace embedding [512]
         - Store average embedding as that character's face identity

      2. For each unknown/diarized speaker (SPEAKER_XX):
         - Sample frames during their segments
         - Detect faces → ArcFace embedding
         - Match against known character embeddings
         - Assign name if similarity > FACE_MATCH_THRESHOLD

    Requires: pip install insightface onnxruntime-gpu
    Falls back gracefully if insightface is not installed.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._app   = None

    def _load_model(self) -> bool:
        """Lazy-load InsightFace ArcFace model."""
        if self._app is not None:
            return True
        try:
            import insightface
            from insightface.app import FaceAnalysis
            provider = "CUDAExecutionProvider" if self.device == "cuda" else "CPUExecutionProvider"
            self._app = FaceAnalysis(
                name="buffalo_l",
                providers=[provider]
            )
            self._app.prepare(ctx_id=0 if self.device == "cuda" else -1,
                              det_size=FACE_DET_SIZE)
            print(f"  [FaceIdentifier] InsightFace loaded on {self.device}")
            return True
        except ImportError:
            print("  [FaceIdentifier] insightface not installed — face-ID skipped.")
            print("                   pip install insightface onnxruntime-gpu")
            return False
        except Exception as error:
            print(f"  [FaceIdentifier] Load failed: {error}")
            return False

    def _get_face_embedding(self, image_path: str) -> Optional[np.ndarray]:
        """
        Detect largest face in image and return its ArcFace embedding [512].
        Returns None if no face detected.
        """
        try:
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                return None
            faces = self._app.get(img)
            if not faces:
                return None
            # Use the largest face (highest detection score)
            best = max(faces, key=lambda f: f.det_score)
            emb = best.normed_embedding   # [512] already L2-normalised
            return emb.astype(np.float32)
        except Exception as error:
            print(f"  [FaceIdentifier] Face detection failed: {error}")
            return None

    def run(
        self,
        video_path: str,
        transcript_segments: List[Dict],
        character_graph,        # svara_vdb.narrative.character_graph.CharacterGraph
        fps: float = 24.0,
    ) -> None:
        """
        Update character_graph in-place with face embeddings and speaker mappings.
        video_path: path to original movie file
        transcript_segments: [{speaker, start_ms, end_ms, text, ...}]
        character_graph: CharacterGraph instance (modified in-place)
        """
        if not self._load_model():
            return

        import tempfile
        tmpdir = tempfile.mkdtemp()

        try:
            # ── Step 1: Build embeddings for named speakers ────────────────
            named_embeddings: Dict[str, List[np.ndarray]] = {}

            named_segs = [s for s in transcript_segments
                          if s.get("speaker", "unknown") not in ("unknown", "")
                          and not s["speaker"].startswith("SPEAKER_")]

            print(f"  [FaceIdentifier] Building embeddings for {len(set(s['speaker'] for s in named_segs))} named speakers...")

            for seg in named_segs:
                speaker  = seg["speaker"]
                start_ms = seg["start_ms"]
                end_ms   = seg["end_ms"]
                duration = end_ms - start_ms

                sample_times = np.linspace(start_ms, end_ms,
                                           SAMPLE_FRAMES_PER_SEG + 2)[1:-1]

                for t_ms in sample_times:
                    frame_path = os.path.join(tmpdir, f"face_{speaker}_{int(t_ms)}.jpg")
                    if _extract_frame_at_ms(video_path, int(t_ms), frame_path):
                        emb = self._get_face_embedding(frame_path)
                        if emb is not None:
                            if speaker not in named_embeddings:
                                named_embeddings[speaker] = []
                            named_embeddings[speaker].append(emb)

            # Average embeddings per named speaker → single identity vector
            identity_vectors: Dict[str, np.ndarray] = {}
            for speaker, embs in named_embeddings.items():
                avg = np.stack(embs, axis=0).mean(axis=0)
                norm = np.linalg.norm(avg)
                if norm > 1e-8:
                    avg = avg / norm
                identity_vectors[speaker] = avg
                character_graph.set_face_embedding(speaker, avg.tolist())
                print(f"    Built identity for '{speaker}' from {len(embs)} faces")

            # ── Step 2: Match SPEAKER_XX labels to named identities ────────
            diarized_segs = [s for s in transcript_segments
                             if s.get("speaker", "").startswith("SPEAKER_")]

            if not diarized_segs or not identity_vectors:
                print("  [FaceIdentifier] No diarized segments to match or no named identities.")
                return

            # Build mapping: SPEAKER_XX → best matching character name
            speaker_id_to_name: Dict[str, str] = {}
            speaker_id_embs:    Dict[str, List[np.ndarray]] = {}

            for seg in diarized_segs:
                spk_id   = seg["speaker"]
                start_ms = seg["start_ms"]
                end_ms   = seg["end_ms"]
                sample_times = np.linspace(start_ms, end_ms,
                                           SAMPLE_FRAMES_PER_SEG + 2)[1:-1]
                for t_ms in sample_times:
                    frame_path = os.path.join(tmpdir, f"dia_{spk_id}_{int(t_ms)}.jpg")
                    if _extract_frame_at_ms(video_path, int(t_ms), frame_path):
                        emb = self._get_face_embedding(frame_path)
                        if emb is not None:
                            if spk_id not in speaker_id_embs:
                                speaker_id_embs[spk_id] = []
                            speaker_id_embs[spk_id].append(emb)

            for spk_id, embs in speaker_id_embs.items():
                avg = np.stack(embs, axis=0).mean(axis=0)
                norm = np.linalg.norm(avg)
                if norm > 1e-8:
                    avg = avg / norm

                best_name = "unknown"
                best_sim  = FACE_MATCH_THRESHOLD

                for char_name, char_emb in identity_vectors.items():
                    sim = _cosine_similarity(avg, char_emb)
                    if sim > best_sim:
                        best_sim  = sim
                        best_name = char_name

                if best_name != "unknown":
                    speaker_id_to_name[spk_id] = best_name
                    print(f"    {spk_id} → '{best_name}' (sim={best_sim:.3f})")

            # Update transcript segments with resolved names
            for seg in transcript_segments:
                spk = seg.get("speaker", "")
                if spk in speaker_id_to_name:
                    seg["speaker"] = speaker_id_to_name[spk]

            resolved = sum(1 for s in transcript_segments
                           if not s.get("speaker", "").startswith("SPEAKER_"))
            print(f"  [FaceIdentifier] Resolved {resolved}/{len(transcript_segments)} segments")

        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def unload(self):
        """Release model memory."""
        if self._app is not None:
            del self._app
            self._app = None
            print("  [FaceIdentifier] Unloaded")
