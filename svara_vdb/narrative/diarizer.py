# RESPONSIBILITY: assigns speaker labels to transcript segments via pyannote diarization
# INPUTS: audio path + transcript segments list
# OUTPUTS: transcript segments with speaker labels merged in

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Optional


# ── Constants ──────────────────────────────────────────────────────────────
MIN_SEGMENT_DURATION_SEC = 0.5   # ignore diarization segments shorter than this
SPEAKER_OVERLAP_THRESHOLD = 0.5  # fraction of segment overlap to assign speaker


def assign_speakers_from_diarization(
    transcript_segments: List[Dict],
    diarization_segments: List[Dict],
) -> List[Dict]:
    """
    Merge diarization speaker labels into transcript segments by timestamp overlap.
    transcript_segments: [{text, start_ms, end_ms, speaker, ...}]
    diarization_segments: [{speaker, start_sec, end_sec}]
    Returns: same list with speaker field updated where diarization is confident.
    """
    for seg in transcript_segments:
        seg_start = seg["start_ms"] / 1000.0
        seg_end   = seg["end_ms"]   / 1000.0
        seg_dur   = max(seg_end - seg_start, 1e-6)

        best_speaker = seg.get("speaker", "unknown")
        best_overlap = 0.0

        for dia in diarization_segments:
            overlap_start = max(seg_start, dia["start_sec"])
            overlap_end   = min(seg_end,   dia["end_sec"])
            overlap       = max(0.0, overlap_end - overlap_start)
            fraction      = overlap / seg_dur

            if fraction > best_overlap:
                best_overlap = fraction
                best_speaker = dia["speaker"]

        if best_overlap >= SPEAKER_OVERLAP_THRESHOLD:
            seg["speaker"] = best_speaker

    return transcript_segments


class Diarizer:
    """
    Adds speaker labels to transcript segments using pyannote.audio.
    Requires HF_TOKEN env var for pyannote model access.
    Falls back to no-op if pyannote is not installed or token is missing.
    """

    def __init__(self, device: str = "cpu", hf_token: Optional[str] = None):
        self.device   = device
        self.hf_token = hf_token or self._get_token()
        self._pipeline = None

    def _get_token(self) -> Optional[str]:
        """Read HF_TOKEN from environment."""
        import os
        return os.environ.get("HF_TOKEN")

    def _load_pipeline(self):
        """Lazy-load pyannote diarization pipeline."""
        if self._pipeline is not None:
            return True
        if not self.hf_token:
            print("  [Diarizer] No HF_TOKEN — speaker diarization skipped.")
            print("  [Diarizer] Set HF_TOKEN env var and accept pyannote terms at:")
            print("             https://hf.co/pyannote/speaker-diarization-3.1")
            return False
        try:
            from pyannote.audio import Pipeline
            import torch
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
            self._pipeline.to(torch.device(self.device))
            print(f"  [Diarizer] pyannote pipeline loaded on {self.device}")
            return True
        except ImportError:
            print("  [Diarizer] pyannote.audio not installed — skipping diarization.")
            print("             pip install pyannote.audio")
            return False
        except Exception as error:
            print(f"  [Diarizer] Pipeline load failed: {error}")
            return False

    def run(
        self,
        audio_path: str,
        transcript_segments: List[Dict],
    ) -> List[Dict]:
        """
        Run diarization on audio_path and merge speaker labels into segments.
        audio_path: path to mono 16kHz WAV
        transcript_segments: list from Transcriber.run()
        Returns: same list with speaker fields updated.
        """
        if not self._load_pipeline():
            return transcript_segments

        try:
            print(f"  [Diarizer] Running diarization on {Path(audio_path).name}...")
            diarization = self._pipeline(audio_path)

            dia_segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                duration = turn.end - turn.start
                if duration < MIN_SEGMENT_DURATION_SEC:
                    continue
                dia_segments.append({
                    "speaker":    speaker,     # "SPEAKER_00", "SPEAKER_01", etc.
                    "start_sec":  turn.start,
                    "end_sec":    turn.end,
                })

            print(f"  [Diarizer] Found {len(dia_segments)} speaker segments")
            result = assign_speakers_from_diarization(transcript_segments, dia_segments)

            # Count how many got a real speaker label
            labeled = sum(1 for s in result if s.get("speaker", "unknown") != "unknown")
            print(f"  [Diarizer] Assigned speakers to {labeled}/{len(result)} segments")
            return result

        except Exception as error:
            print(f"  [Diarizer] Diarization failed: {error} — returning original segments")
            return transcript_segments

    def unload(self):
        """Free GPU memory."""
        if self._pipeline is not None:
            import torch
            del self._pipeline
            self._pipeline = None
            torch.cuda.empty_cache()
            print("  [Diarizer] Unloaded")
