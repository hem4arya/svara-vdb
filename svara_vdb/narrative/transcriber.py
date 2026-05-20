"""
svara_vdb/narrative/transcriber.py

Dialogue transcript ingestion.

Priority order:
  1. SRT/ASS subtitle file (provided by user) — zero GPU, instant
  2. Embedded subtitles in video (extracted via ffmpeg) — zero GPU
  3. WhisperX transcription + pyannote diarization — 3GB VRAM, fallback

All three paths produce the same transcript.json format.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Dict


def _parse_srt(srt_path: str) -> List[Dict]:
    """
    Parse SRT subtitle file into a list of dialogue entries.
    Returns: [{text, start_ms, end_ms, speaker}]

    Handles both plain SRT and labeled SRT formats:
      Plain:   "Hello, how are you?"
      Labeled: "TYLER: Hello, how are you?"
    """
    entries = []
    content = Path(srt_path).read_text(encoding="utf-8", errors="replace")
    blocks  = re.split(r"\n\s*\n", content.strip())

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue

        # Parse timestamp line: 00:01:02,345 --> 00:01:05,678
        ts_match = re.search(
            r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
            lines[1]
        )
        if not ts_match:
            continue

        def _ms(h, m, s, ms):
            return int(h)*3600000 + int(m)*60000 + int(s)*1000 + int(ms)

        g = ts_match.groups()
        start_ms = _ms(g[0], g[1], g[2], g[3])
        end_ms   = _ms(g[4], g[5], g[6], g[7])

        # Dialogue text (may span multiple lines)
        text_lines = lines[2:]
        text = " ".join(text_lines).strip()

        # Strip HTML tags often present in SRT
        text = re.sub(r"<[^>]+>", "", text).strip()

        # Detect labeled speaker: "TYLER: some text"
        speaker_match = re.match(r"^([A-Z][A-Z\s]{1,30}):\s*(.+)$", text)
        if speaker_match:
            speaker = speaker_match.group(1).strip().title()
            text    = speaker_match.group(2).strip()
        else:
            speaker = "unknown"

        if text:
            entries.append({
                "text":     text,
                "start_ms": start_ms,
                "end_ms":   end_ms,
                "speaker":  speaker,
                "source":   "srt",
            })

    return entries


def _extract_embedded_subtitles(video_path: str, out_srt: str) -> bool:
    """
    Try to extract embedded subtitle stream from video using ffmpeg.
    Returns True if extraction succeeded.
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", video_path,
             "-map", "0:s:0", out_srt],
            capture_output=True, text=True
        )
        return Path(out_srt).exists() and Path(out_srt).stat().st_size > 100
    except Exception:
        return False


def _whisperx_transcribe(audio_path: str, device: str = "cpu",
                         hf_token: Optional[str] = None) -> List[Dict]:
    """
    Fallback: WhisperX transcription + pyannote diarization.
    Requires: pip install whisperx
    """
    import whisperx

    model = whisperx.load_model(
        "large-v3-turbo", device=device,
        compute_type="int8" if device == "cpu" else "float16"
    )
    audio  = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=8)
    del model

    # Forced alignment for word-level timestamps
    align_model, metadata = whisperx.load_align_model(
        language_code=result["language"], device=device
    )
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, device
    )
    del align_model

    # Diarization (needs HF token)
    entries = []
    if hf_token:
        try:
            diarize_model    = whisperx.DiarizationPipeline(
                use_auth_token=hf_token, device=device
            )
            diarize_segments = diarize_model(audio)
            result           = whisperx.assign_word_speakers(diarize_segments, result)
        except Exception as e:
            print(f"  Diarization skipped: {e}")

    for seg in result.get("segments", []):
        entries.append({
            "text":     seg.get("text", "").strip(),
            "start_ms": int(seg.get("start", 0) * 1000),
            "end_ms":   int(seg.get("end", 0)   * 1000),
            "speaker":  seg.get("speaker", "unknown"),
            "source":   "whisperx",
        })

    return entries


class Transcriber:
    """
    Produces transcript.json for a movie.
    Tries SRT → embedded subtitles → WhisperX, in that order.
    """

    def __init__(self, device: str = "cpu", hf_token: Optional[str] = None):
        self.device   = device
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")

    def run(self, video_path: str, movie_id: str, movie_dir: str,
            subtitle_path: Optional[str] = None) -> List[Dict]:
        import os, tempfile

        out_path = Path(movie_dir) / "transcript.json"
        entries  = []

        # ── Path 1: User-provided SRT ──────────────────────────────────
        if subtitle_path and Path(subtitle_path).exists():
            print(f"  Transcriber: using provided subtitle file: {subtitle_path}")
            entries = _parse_srt(subtitle_path)
            print(f"  Parsed {len(entries)} dialogue blocks from SRT")

        # ── Path 2: Embedded subtitles ─────────────────────────────────
        if not entries:
            with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as f:
                tmp_srt = f.name
            if _extract_embedded_subtitles(video_path, tmp_srt):
                print(f"  Transcriber: found embedded subtitles in video")
                entries = _parse_srt(tmp_srt)
                print(f"  Parsed {len(entries)} dialogue blocks from embedded subs")
            try:
                os.unlink(tmp_srt)
            except Exception:
                pass

        # ── Path 3: WhisperX fallback ──────────────────────────────────
        if not entries:
            print(f"  Transcriber: no subtitles found — falling back to WhisperX")
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    tmp_wav = f.name
                _extract_audio(video_path, tmp_wav)
                entries = _whisperx_transcribe(tmp_wav, self.device, self.hf_token)
                print(f"  WhisperX: transcribed {len(entries)} segments")
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass
            except ImportError:
                print("  WhisperX not installed — transcript will be empty")
            except Exception as e:
                print(f"  WhisperX failed: {e}")

        # ── Write transcript.json ──────────────────────────────────────
        with open(out_path, "w") as f:
            json.dump({"movie_id": movie_id, "segments": entries}, f, indent=2)
        print(f"  transcript.json: {len(entries)} segments → {out_path}")

        return entries


def _extract_audio(video_path: str, out_wav: str):
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-ac", "1", "-ar", "16000", out_wav
    ], capture_output=True, check=True)


import os
