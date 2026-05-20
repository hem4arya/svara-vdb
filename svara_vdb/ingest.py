"""
svara_vdb/ingest.py

Full ingest pipeline. Stages 1-9 as defined in the implementation plan.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import DatabaseConfig, MovieMeta
from .storage import LatentWriter, PixelWriter, PixelArchive
from .scene_memory import SceneMemory
from svara_core.aesthetic_extractor import AestheticExtractor
from svara_core.motion_extractor import MotionExtractor
from svara_core.imagebind_encoder import ImageBindEncoder


def _ffprobe(video_path: str) -> dict:
    """Run ffprobe and return stream info."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", video_path],
        capture_output=True, text=True, check=True
    )
    info = json.loads(result.stdout)
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = vstream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    total_frames = int(vstream.get("nb_frames", 0))
    if total_frames == 0:
        dur = float(info["format"].get("duration", 0))
        total_frames = int(dur * fps)
    w = int(vstream["width"])
    h = int(vstream["height"])
    return {"fps": fps, "total_frames": total_frames, "width": w, "height": h,
            "duration_sec": total_frames / fps}


def _extract_audio(video_path: str, out_path: str, sample_rate: int = 16000):
    """Extract mono 16kHz WAV from video using ffmpeg."""
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-ac", "1", "-ar", str(sample_rate), out_path
    ], capture_output=True, check=True)


def _read_frames_batch(video_path: str, start: int, count: int,
                       target_h: int = 512, target_w: int = 512) -> np.ndarray:
    """
    Read a batch of frames using ffmpeg pipe.
    Returns [count, 3, target_h, target_w] uint8 channel-first.
    """
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"select=gte(n\\,{start})",
        "-frames:v", str(count),
        "-vf", f"scale={target_w}:{target_h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    ]
    result = subprocess.run(cmd, capture_output=True)
    raw = np.frombuffer(result.stdout, dtype=np.uint8)
    n_full = len(raw) // (target_h * target_w * 3)
    if n_full == 0:
        return np.zeros((0, 3, target_h, target_w), dtype=np.uint8)
    raw = raw[:n_full * target_h * target_w * 3]
    frames_hwc = raw.reshape(n_full, target_h, target_w, 3)
    return frames_hwc.transpose(0, 3, 1, 2)  # → [N, 3, H, W]


def _build_window_indexes(
    db_root: Path,
    all_visual: List[np.ndarray],
    all_aesthetic: List[np.ndarray],
    all_motion: List[np.ndarray],
    all_entries: List[dict],
):
    """Build window-level FAISS indexes and frame_map.json."""
    try:
        import faiss
    except ImportError:
        print("  WARNING: faiss not installed — skipping window FAISS build.")
        return

    idx_dir = db_root / "indexes"
    idx_dir.mkdir(exist_ok=True)

    def _build(vecs, dim, path):
        vecs = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.maximum(norms, 1e-8)
        idx = faiss.IndexFlatIP(dim)
        idx.add(vecs)
        faiss.write_index(idx, str(path))
        print(f"  FAISS: wrote {idx.ntotal} vectors → {path.name}")

    _build(all_visual,    1024, idx_dir / "visual.faiss")
    _build(all_aesthetic, 512,  idx_dir / "aesthetic.faiss")
    _build(all_motion,    256,  idx_dir / "motion.faiss")

    with open(idx_dir / "frame_map.json", "w") as f:
        json.dump(all_entries, f)
    print(f"  frame_map.json: {len(all_entries)} entries")


class Ingester:
    """
    Full movie ingest pipeline.

    Usage:
        ingester = Ingester(db_root="/mnt/new-volume/CLEAN/VDB/svara_db")
        ingester.ingest("blade_runner.mp4", movie_id="blade_runner_2049")
    """

    TARGET_H = 512
    TARGET_W = 512
    BATCH_FRAMES = 120      # frames per read batch (5s at 24fps)
    WINDOW_SIZE  = 12       # frames per feature window
    WINDOW_STRIDE = 6       # stride between windows

    def __init__(self, db_root: str, device: str = "cpu"):
        self.db_root   = Path(db_root)
        self.device    = device
        self.db_root.mkdir(parents=True, exist_ok=True)
        (self.db_root / "movies").mkdir(exist_ok=True)
        (self.db_root / "indexes").mkdir(exist_ok=True)
        (self.db_root / "models").mkdir(exist_ok=True)

        self.aesthetic_extractor = AestheticExtractor()
        self.motion_extractor    = MotionExtractor(
            pca_path=str(self.db_root / "indexes" / "motion_pca.pkl"),
            device=device,
        )
        self.scene_memory = SceneMemory(str(self.db_root))
        self._encoder: Optional[ImageBindEncoder] = None

    def _get_encoder(self) -> ImageBindEncoder:
        if self._encoder is None:
            self._encoder = ImageBindEncoder(device=self.device)
        return self._encoder

    def _unload_encoder(self):
        if self._encoder is not None:
            self._encoder.unload()
            self._encoder = None

    # ──────────────────────────────────────────────────────────────────────

    def ingest(self, video_path: str, movie_id: Optional[str] = None,
               subtitle_path: Optional[str] = None,
               skip_narrative: bool = False):
        """
        Run the full 9-stage ingest pipeline for one movie.
        """
        video_path = str(video_path)
        if movie_id is None:
            movie_id = Path(video_path).stem

        movie_dir = self.db_root / "movies" / movie_id
        movie_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  INGESTING: {movie_id}")
        print(f"{'='*60}")

        # ── Stage 1: Probe ────────────────────────────────────────────────
        print("\n[Stage 1] Probe")
        probe = _ffprobe(video_path)
        fps           = probe["fps"]
        total_frames  = probe["total_frames"]
        orig_h, orig_w = probe["height"], probe["width"]
        print(f"  {fps:.2f}fps  {total_frames} frames  {orig_w}×{orig_h}")

        meta = MovieMeta(
            movie_id=movie_id, title=movie_id, source_file=video_path,
            fps=fps, total_frames=total_frames,
            duration_sec=probe["duration_sec"],
            resolution=[self.TARGET_H, self.TARGET_W],
            original_resolution=[orig_h, orig_w],
        )

        # ── Stage 2: Frame Extraction + Pixel Zarr ───────────────────────
        print("\n[Stage 2] Frame extraction → pixels.zarr")
        pix_writer = PixelWriter(str(self.db_root), movie_id, self.TARGET_H, self.TARGET_W)
        frame_start = 0
        while frame_start < total_frames:
            batch = _read_frames_batch(
                video_path, frame_start, self.BATCH_FRAMES,
                self.TARGET_H, self.TARGET_W
            )
            if batch.shape[0] == 0:
                break
            pix_writer.append(batch)
            frame_start += batch.shape[0]
            if frame_start % (self.BATCH_FRAMES * 10) == 0:
                print(f"    frame {frame_start}/{total_frames}")
        pix_writer.close()
        meta.has_pixels = True

        # ── Stage 3: VAE Encoding → Latents ──────────────────────────────
        print("\n[Stage 3] VAE encoding → latents.safetensors")
        self._encode_latents(video_path, movie_id, movie_dir, total_frames, fps)
        meta.has_latents = True

        # ── Stage 4: Scene Detection ──────────────────────────────────────
        print("\n[Stage 4] Scene detection (TransNetV2)")
        scene_boundaries = self.scene_memory.detect_scenes(video_path)
        print(f"  {len(scene_boundaries)} scenes detected")

        # ── Stage 5 + 6: ImageBind + Aesthetic + Motion ──────────────────
        print("\n[Stage 5+6] ImageBind encoding + aesthetic + motion features")
        (scene_embeddings, window_visuals, window_aesthetics,
         window_motions, window_entries, raw_motion_features) = \
            self._extract_features(
                video_path, movie_id, total_frames, fps, scene_boundaries
            )
        meta.has_window_index = True
        meta.has_scene_index  = True

        # ── Stage 6b: Fit PCA (first movie) ──────────────────────────────
        if not self.motion_extractor.is_pca_fitted and raw_motion_features:
            print("\n[Stage 6b] Fitting MotionPCA...")
            self.motion_extractor.fit_pca(
                raw_motion_features,
                save_path=str(self.db_root / "indexes" / "motion_pca.pkl")
            )
            # Re-transform all raw features with the now-fitted PCA
            window_motions = [
                self.motion_extractor.transform_raw(raw)
                for raw in raw_motion_features
            ]

        # ── Stage 7: Narrative Intelligence ──────────────────────────────
        if not skip_narrative:
            self._run_narrative_stage(
                video_path, movie_id, movie_dir, fps,
                subtitle_path=subtitle_path
            )
            meta.has_narrative = True

        # ── Stage 8: Build FAISS Indexes ─────────────────────────────────
        print("\n[Stage 8] Building FAISS indexes")
        self.scene_memory.add_scenes(
            movie_id, scene_boundaries,
            np.array(scene_embeddings, dtype=np.float32),
            total_frames, fps
        )
        self.scene_memory.save()

        _build_window_indexes(
            self.db_root, window_visuals, window_aesthetics,
            window_motions, window_entries
        )

        # ── Stage 9: Write metadata ───────────────────────────────────────
        print("\n[Stage 9] Writing metadata")
        with open(movie_dir / "meta.json", "w") as f:
            f.write(meta.model_dump_json(indent=2))
        self._update_db_config(movie_id, len(window_entries), len(scene_boundaries))
        self._unload_encoder()

        print(f"\n✓ Ingest complete: {movie_id}")
        print(f"  Scenes:  {len(scene_boundaries)}")
        print(f"  Windows: {len(window_entries)}")

    # ──────────────────────────────────────────────────────────────────────

    def _encode_latents(self, video_path, movie_id, movie_dir,
                        total_frames, fps):
        """Stage 3: VAE-encode all frames → latents.safetensors"""
        try:
            import torch
            from diffusers import AutoencoderKL

            vae = AutoencoderKL.from_pretrained(
                "stabilityai/sd-vae-ft-mse"
            ).to(self.device).half()
            vae.eval()

            writer = LatentWriter(str(self.db_root), movie_id)
            frame_start = 0

            while frame_start < total_frames:
                batch = _read_frames_batch(
                    video_path, frame_start, self.BATCH_FRAMES,
                    self.TARGET_H, self.TARGET_W
                )
                if batch.shape[0] == 0:
                    break
                # [B, 3, H, W] uint8 → float32 normalised to [-1, 1]
                t = torch.from_numpy(batch).float() / 127.5 - 1.0
                t = t.to(self.device).half()
                with torch.no_grad():
                    latents = vae.encode(t).latent_dist.sample()
                    latents = latents * 0.18215
                writer.append(latents.cpu())
                frame_start += batch.shape[0]
                if frame_start % (self.BATCH_FRAMES * 5) == 0:
                    print(f"    VAE frame {frame_start}/{total_frames}")

            writer.save()
            del vae
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  VAE encoding skipped ({e}). Latents will be empty stubs.")
            import torch
            from safetensors.torch import save_file
            stub = torch.zeros(total_frames, 4, 64, 64, dtype=torch.float16)
            save_file({"latents": stub},
                      str(self.db_root / "movies" / movie_id / "latents.safetensors"))

    def _extract_features(self, video_path, movie_id, total_frames, fps,
                          scene_boundaries):
        """Stages 5+6: ImageBind + aesthetic + motion for scenes and windows."""
        import torch

        encoder = self._get_encoder()

        scene_embeddings    = []
        window_visuals      = []
        window_aesthetics   = []
        window_motions      = []
        window_entries      = []
        raw_motion_features = []

        # ── Scene-level embeddings ────────────────────────────────────────
        print("  Computing scene embeddings...")
        for start_f, end_f in scene_boundaries:
            n_frames = end_f - start_f
            # Sample 8 evenly-spaced frames
            sample_indices = np.linspace(start_f, end_f - 1, min(8, n_frames)).astype(int)
            sample_start   = int(sample_indices[0])
            sample_count   = int(sample_indices[-1]) - sample_start + 1

            frames = _read_frames_batch(
                video_path, sample_start, sample_count,
                self.TARGET_H, self.TARGET_W
            )
            if frames.shape[0] == 0:
                scene_embeddings.append(np.zeros(1024, dtype=np.float32))
                continue

            # Sample only the needed frames
            local_idx = (sample_indices - sample_start).clip(0, frames.shape[0]-1)
            sampled   = frames[local_idx]  # [8, 3, H, W]
            emb = encoder.encode_frames(sampled, aggregate="mean")
            scene_embeddings.append(emb.numpy())

        # ── Window-level features ─────────────────────────────────────────
        print("  Computing window-level features...")
        global_idx = 0
        frame_start = 0

        while frame_start < total_frames:
            batch = _read_frames_batch(
                video_path, frame_start, self.BATCH_FRAMES,
                self.TARGET_H, self.TARGET_W
            )
            if batch.shape[0] == 0:
                break

            # Slide windows over this batch
            for w_start in range(0, batch.shape[0] - self.WINDOW_SIZE + 1,
                                 self.WINDOW_STRIDE):
                window = batch[w_start:w_start + self.WINDOW_SIZE]  # [12, 3, H, W]
                abs_start = frame_start + w_start
                abs_end   = abs_start + self.WINDOW_SIZE

                # Visual embedding (ImageBind)
                vis_emb = encoder.encode_frames(window, aggregate="mean").numpy()

                # Aesthetic (CPU, no model)
                win_hwc = window.transpose(0, 2, 3, 1)  # [12, H, W, 3]
                aes_emb = self.aesthetic_extractor(win_hwc)

                # Motion (RAFT or bootstrap)
                raw_mot = self.motion_extractor.extract_raw(win_hwc)
                mot_emb = self.motion_extractor(win_hwc)

                # Metadata
                mean_luma = float(win_hwc[..., :].mean() / 255.0)
                mean_mag  = float(np.abs(np.diff(
                    win_hwc.astype(np.float32), axis=0
                ).mean()))

                window_visuals.append(vis_emb)
                window_aesthetics.append(aes_emb)
                window_motions.append(mot_emb)
                raw_motion_features.append(raw_mot)
                window_entries.append({
                    "movie_id":              movie_id,
                    "start_frame":           abs_start,
                    "end_frame":             abs_end,
                    "mean_motion_magnitude": mean_mag,
                    "dominant_luma":         mean_luma,
                })
                global_idx += 1

            frame_start += batch.shape[0]
            if frame_start % (self.BATCH_FRAMES * 10) == 0:
                print(f"    features frame {frame_start}/{total_frames} "
                      f"({global_idx} windows)")

        return (scene_embeddings, window_visuals, window_aesthetics,
                window_motions, window_entries, raw_motion_features)

    def _run_narrative_stage(self, video_path: str, movie_id: str,
                             movie_dir: Path, fps: float,
                             subtitle_path: Optional[str] = None):
        """
        Stage 7: Full narrative intelligence pipeline.
        Runs sequentially so only one model is in VRAM at a time.
        7a. Transcription (SRT → embedded subs → WhisperX)
        7b. Speaker diarization (pyannote)
        7c. Face → speaker mapping (InsightFace)
        7d. Relationship extraction (Phi-3 or rule-based)
        7e. Dialogue FAISS index
        """
        print("\n[Stage 7] Narrative intelligence")

        from .narrative.transcriber import Transcriber
        from .narrative.diarizer import Diarizer
        from .narrative.face_id import FaceIdentifier
        from .narrative.relation_extractor import RelationExtractor
        from .narrative.character_graph import CharacterGraph

        # 7a — Transcription ───────────────────────────────────────────────
        print("  [7a] Transcription")
        tr = Transcriber(device=self.device)
        transcript = tr.run(video_path, movie_id, str(movie_dir),
                            subtitle_path=subtitle_path)
        del tr

        if not transcript:
            print("  [7] No transcript — skipping narrative stages")
            return

        # 7b — Speaker diarization ─────────────────────────────────────────
        print("  [7b] Speaker diarization")
        audio_path = str(movie_dir / "audio_tmp.wav")
        try:
            _extract_audio(video_path, audio_path)
            dia = Diarizer(device=self.device)
            transcript = dia.run(audio_path, transcript)
            dia.unload()
        except Exception as error:
            print(f"  [7b] Diarization failed: {error}")
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

        # 7c — Character graph from transcript ────────────────────────────
        print("  [7c] Building character graph")
        cg = CharacterGraph(movie_id)
        cg.build_from_transcript(transcript, fps=fps)

        # 7d — Face → speaker identity mapping ────────────────────────────
        print("  [7d] Face identity mapping")
        fi = FaceIdentifier(device=self.device)
        fi.run(video_path, transcript, cg, fps=fps)
        fi.unload()

        # 7e — Relationship extraction ─────────────────────────────────────
        print("  [7e] Relationship extraction")
        re = RelationExtractor(device=self.device, use_llm=True)
        re.run(transcript, cg)
        re.unload()

        # Save character graph
        cg.save(str(movie_dir))

        # Update transcript with resolved speakers
        transcript_path = movie_dir / "transcript.json"
        with open(transcript_path, "w") as f:
            json.dump({"movie_id": movie_id, "segments": transcript}, f, indent=2)

        # 7f — Dialogue FAISS index ────────────────────────────────────────
        print("  [7f] Building dialogue FAISS index")
        self._build_dialogue_index(transcript, movie_id)

    def _build_dialogue_index(self, transcript: List[dict], movie_id: str):
        """Build dialogue.faiss from SBERT embeddings of transcript segments."""
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            known = [s for s in transcript
                     if s.get("text", "").strip()
                     and s.get("speaker", "unknown") != "unknown"]

            if not known:
                print("  [7f] No named dialogue to index")
                return

            print(f"  [7f] Encoding {len(known)} dialogue segments with SBERT...")
            sbert = SentenceTransformer("all-MiniLM-L6-v2")
            texts = [s["text"] for s in known]
            embs  = sbert.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False)
            del sbert

            idx_dir = self.db_root / "indexes"
            dia_idx = faiss.IndexFlatIP(384)
            dia_idx.add(embs.astype(np.float32))
            faiss.write_index(dia_idx, str(idx_dir / "dialogue.faiss"))

            dialogue_map = []
            for i, seg in enumerate(known):
                dialogue_map.append({
                    "movie_id":    movie_id,
                    "speaker":     seg.get("speaker", "unknown"),
                    "addressee":   seg.get("addressee", "unknown"),
                    "text":        seg["text"],
                    "start_ms":    seg.get("start_ms", 0),
                    "end_ms":      seg.get("end_ms", 0),
                    "start_frame": int(seg.get("start_ms", 0) / 1000.0 * 24),
                    "end_frame":   int(seg.get("end_ms",   0) / 1000.0 * 24),
                    "sentiment":   seg.get("sentiment", "unknown"),
                })
            with open(idx_dir / "dialogue_map.json", "w") as f:
                json.dump(dialogue_map, f, indent=2)

            print(f"  [7f] dialogue.faiss: {dia_idx.ntotal} entries")

        except ImportError as error:
            print(f"  [7f] Dialogue index skipped: {error}")
        except Exception as error:
            print(f"  [7f] Dialogue index failed: {error}")

    def _update_db_config(self, movie_id: str, n_windows: int, n_scenes: int):

        """Update db_config.json with new movie."""
        config_path = self.db_root / "db_config.json"
        if config_path.exists():
            cfg = DatabaseConfig.model_validate_json(config_path.read_text())
        else:
            cfg = DatabaseConfig()

        if movie_id not in cfg.movies:
            cfg.movies.append(movie_id)
        cfg.total_window_entries += n_windows
        cfg.total_scene_entries  += n_scenes

        import time
        cfg.last_updated = str(time.time())
        config_path.write_text(cfg.model_dump_json(indent=2))
