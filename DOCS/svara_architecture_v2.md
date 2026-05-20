# Svara Native Video Database & Neural Shader Pipeline
## Architecture Document — v2

> **Stack:** Python · PyTorch · safetensors · Zarr · FAISS  
> **Purpose:** Native phonk video editor — full movies as footage sources,  
> audio-driven timestamp retrieval, GPU-streamed pixel shaders  
> **Last revised:** May 2026

---

## Table of Contents

1. [Core Philosophy](#1-core-philosophy)
2. [The Fundamental Shift From v1](#2-the-fundamental-shift-from-v1)
3. [System Overview](#3-system-overview)
4. [The Three-Layer Memory Model](#4-the-three-layer-memory-model)
5. [Ingest Pipeline](#5-ingest-pipeline)
6. [Storage Layout](#6-storage-layout)
7. [Index Architecture — Frame Level](#7-index-architecture--frame-level)
8. [Audio Latent Encoder](#8-audio-latent-encoder)
9. [Retrieval Pipeline](#9-retrieval-pipeline)
10. [Two Retrieval Modes](#10-two-retrieval-modes)
11. [GPU Streaming Bridge](#11-gpu-streaming-bridge)
12. [Neural Shader Pipeline](#12-neural-shader-pipeline)
13. [Style Anchoring](#13-style-anchoring)
14. [Compatibility Scorer](#14-compatibility-scorer)
15. [Feedback Loop](#15-feedback-loop)
16. [Full Data Flow — End to End](#16-full-data-flow--end-to-end)
17. [Memory & VRAM Budget](#17-memory--vram-budget)
18. [Phonk-Specific Index Mappings](#18-phonk-specific-index-mappings)
19. [Implementation Roadmap](#19-implementation-roadmap)

---

## 1. Core Philosophy

### The Movie Is Not a Clip Library

The biggest mistake in naive video database design is pre-cutting source footage into "clips" before the editor has said anything. This is wrong because:

- **The movie's original editor cut for narrative reasons.** Svara cuts for beat reasons. These grids are completely different.
- **Duration is unknown at ingest time.** A snare hit needs 0.3 seconds. A melodic breakdown needs 6 seconds. No pre-cut system can know this.
- **Pre-cutting destroys continuity.** If the audio needs 4 seconds of footage that spans what would have been two pre-cut clips, you've lost it.

**The movie stays whole. Forever. The audio decides where to cut and for how long.**

### The GPU Is a Desk, Not a Warehouse

A 2-hour film at 512×512 float16 is ~450GB. It will never fit in GPU VRAM. This is not a problem — it is the wrong mental model.

The GPU is a **desk**. You bring exactly what you're working on right now to the desk, work on it, then put it back. At any moment, the desk holds 3–5 seconds of footage. That's ~50MB. Perfectly manageable.

The warehouse (disk) holds the whole movie. The index (FAISS, in RAM) tells you where to look. The desk (GPU VRAM) holds only the active segment.

### Two Representations, Two Jobs

```
Latent space  →  for storage efficiency and search
                 small vectors, seekable, FAISS-indexed
                 NEVER touched by shaders

Pixel space   →  for shader operations
                 decoded on GPU from latent on demand
                 only the active segment, never the full movie
```

These are not competing. They are two representations of the same footage serving two different stages of the pipeline.

---

## 2. The Fundamental Shift From v1

| v1 (Wrong) | v2 (Correct) |
|---|---|
| Pre-cut movie into ~1000 clips at ingest | Movie stored whole, never pre-cut |
| Clip boundaries decided by scene detector | Boundaries decided by audio at query time |
| Fixed clip durations in database | Duration always comes from audio |
| Retrieve a clip object | Retrieve a timestamp range |
| Latents decoded and handed to editor | Latents used for search only; pixels streamed to shader |
| Full movie processed into GPU-ready tensors | Only active 3-5 second window ever on GPU |

---

## 3. System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            SVARA SYSTEM                                  │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                     NATIVE VIDEO DATABASE                         │  │
│  │                                                                    │  │
│  │  DISK STORAGE                                                      │  │
│  │  ─────────────────────────────────────────────────────────────    │  │
│  │  movies/{id}/latents.safetensors   [F, 4, H/8, W/8]  float16     │  │
│  │                                    seekable, mmap'd               │  │
│  │                                    ~30GB per 2hr film             │  │
│  │                                                                    │  │
│  │  movies/{id}/pixels.zarr           [F, 3, H, W]  uint8            │  │
│  │                                    chunked, compressed            │  │
│  │                                    only active segment loaded     │  │
│  │                                                                    │  │
│  │  RAM (indexes, always resident)                                    │  │
│  │  ─────────────────────────────────────────────────────────────    │  │
│  │  visual.faiss       frame-level CLIP embeddings                   │  │
│  │  aesthetic.faiss    frame-level color/texture/luma                │  │
│  │  motion.faiss       frame-level optical flow summaries            │  │
│  │  audio_visual.faiss cross-modal aligned space                     │  │
│  │                                                                    │  │
│  └──────────────────────────────┬─────────────────────────────────────┘  │
│                                 │                                        │
│                    Audio latent + duration T                             │
│                                 ↓                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                      RETRIEVAL ENGINE                             │  │
│  │                                                                    │  │
│  │  Multi-index FAISS search → candidate timestamps                  │  │
│  │  Coherence validation → does T seconds hold together?             │  │
│  │  Compatibility rerank → fits the current sequence?                │  │
│  │                                                                    │  │
│  │  Output: (movie_id, start_frame, end_frame)                       │  │
│  │                                                                    │  │
│  └──────────────────────────────┬─────────────────────────────────────┘  │
│                                 │                                        │
│                    Timestamp range + duration                            │
│                                 ↓                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                     GPU STREAMING BRIDGE                          │  │
│  │                                                                    │  │
│  │  Load segment latent to GPU    ← kilobytes, instant               │  │
│  │  VAE decode on GPU             ← stays in VRAM                    │  │
│  │  Pixel frames ready            ← [T*fps, 3, H, W]                 │  │
│  │                                                                    │  │
│  └──────────────────────────────┬─────────────────────────────────────┘  │
│                                 │                                        │
│                    Pixel tensors in GPU VRAM                             │
│                                 ↓                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                    NEURAL SHADER PIPELINE                         │  │
│  │                                                                    │  │
│  │  Tier 1: Neural Transition Shaders   (warp, blend, glitch cut)    │  │
│  │  Tier 2: Look Shaders                (grade, grain, VHS, chroma)  │  │
│  │  Tier 3: Audio Reactive Shaders      (beat pulse, bass distort)   │  │
│  │                                                                    │  │
│  └──────────────────────────────┬─────────────────────────────────────┘  │
│                                 │                                        │
│                         Blend loss signal                                │
│                                 ↓                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                  NEURAL DIRECTOR FEEDBACK LOOP                    │  │
│  │  Blend loss → compatibility scorer training (async)               │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 4. The Three-Layer Memory Model

```
┌─────────────────────────────────────────────────────────┐
│  LAYER 1 — DISK                                         │
│  What:  Full movie, two representations                 │
│  Size:  ~30GB latents + ~200GB pixels per 2hr film      │
│  Access: Memory-mapped (mmap). Seeking is O(1).         │
│  Never: Fully loaded. Ever.                             │
├─────────────────────────────────────────────────────────┤
│  LAYER 2 — RAM                                          │
│  What:  FAISS indexes (frame-level feature vectors)     │
│  Size:  ~2–4GB per 2hr film (all indexes combined)      │
│  Access: Always resident. ANN search in microseconds.   │
│  Never: Pixel data. Latent tensors.                     │
├─────────────────────────────────────────────────────────┤
│  LAYER 3 — GPU VRAM                                     │
│  What:  Active segment only. Latent → decoded pixels.   │
│  Size:  ~50–100MB (3–5 seconds of footage at a time)    │
│  Access: Direct GPU ops. No PCIe transfer mid-pipeline. │
│  Never: More than the active segment. Full movie.       │
└─────────────────────────────────────────────────────────┘
```

This model means:
- **Search is fast** because indexes live in RAM
- **Load is instant** because mmap means seeking without reading
- **Shaders are fast** because pixels never leave GPU between decode and output
- **VRAM is never exhausted** because only the active window lives there

---

## 5. Ingest Pipeline

Ingest is **offline and one-time per movie**. It produces both representations and all indexes. Cost here does not matter. Thoroughness does.

```
┌────────────────────────────────────────────────────────────────┐
│                       INGEST PIPELINE                          │
│                                                                │
│  Input: Raw movie file (any format — decord handles it)        │
│                                                                │
│  Step 1: Frame Extraction                                      │
│  ────────────────────────                                      │
│  decord VideoReader → stream frames sequentially               │
│  Resize to 512×512 (or native if ≤ 512)                        │
│  Write to pixels.zarr in chunks of 120 frames (5s at 24fps)   │
│  Chunk shape: [120, 3, 512, 512] uint8                         │
│  Compression: Blosc2 + lz4 (fast random access, good ratio)   │
│                                                                │
│  Step 2: VAE Encoding (latent representation)                  │
│  ─────────────────────────────────────────────                 │
│  Process in batches of 120 frames (fits in VRAM)               │
│  SD VAE encoder (frozen) → float16 [120, 4, 64, 64]           │
│  Append to latents.safetensors (streaming write)               │
│  Final shape: [total_frames, 4, 64, 64]                        │
│                                                                │
│  Step 3: Frame-Level Feature Extraction (for indexes)          │
│  ──────────────────────────────────────────────────────        │
│  Sliding window: 0.5s windows, 0.25s stride                    │
│                                                                │
│  For each window [W frames]:                                   │
│                                                                │
│    3a. Visual embedding                                        │
│        CLIP ViT-L/14 on mean frame → [768] float32             │
│        Represents: semantic content of this moment             │
│                                                                │
│    3b. Aesthetic features                                      │
│        Color histogram (Lab space, 32 bins/ch) → [96]         │
│        Mean luminance per frame → [W] curve                    │
│        Texture FFT magnitude → [64]                            │
│        Concat → [512] float32                                  │
│        Represents: how this moment looks and feels             │
│                                                                │
│    3c. Motion features                                         │
│        RAFT optical flow between consecutive frames            │
│        PCA compress → [256] float32                            │
│        Also store: mean magnitude (scalar), direction (angle)  │
│        Represents: how this moment moves                       │
│                                                                │
│    3d. Store index entry                                       │
│        {                                                       │
│          "movie_id": str,                                      │
│          "start_frame": int,                                   │
│          "end_frame": int,                                     │
│          "visual_vec": [768],                                  │
│          "aesthetic_vec": [512],                               │
│          "motion_vec": [256],                                  │
│          "mean_motion_magnitude": float,                       │
│          "dominant_luma": float,                               │
│          "has_dialogue": bool,    ← face + lip movement detect │
│          "has_text": bool,        ← subtitle/credits detector  │
│        }                                                       │
│                                                                │
│  Step 4: Build FAISS Indexes                                   │
│  ────────────────────────────                                  │
│  Add all window entries to:                                    │
│    visual.faiss       IVF2048,Flat  on [768] visual vecs       │
│    aesthetic.faiss    IVF1024,Flat  on [512] aesthetic vecs    │
│    motion.faiss       IVF1024,Flat  on [256] motion vecs       │
│    audio_visual.faiss IVF2048,Flat  on [512] AV aligned vecs  │
│                                                                │
│  Step 5: Write movie metadata                                  │
│  ─────────────────────────────                                 │
│  meta.json: fps, total_frames, resolution,                     │
│             duration_sec, title, ingest_timestamp              │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

### Why Two Representations on Disk?

| | latents.safetensors | pixels.zarr |
|---|---|---|
| **Used for** | Index search, style anchoring | Shader input after GPU decode |
| **Size (2hr film)** | ~28GB | ~180GB |
| **Access pattern** | Random seek to any frame | Sequential read of short segment |
| **Format** | float16 mmap | uint8 chunked compressed |
| **On GPU** | Active segment only (~MB) | Never — pixels decoded from latent on GPU |

---

## 6. Storage Layout

```
svara_db/
│
├── movies/
│   ├── {movie_id}/
│   │   ├── latents.safetensors     # float16 [F, 4, 64, 64] — full film VAE latents
│   │   ├── pixels.zarr             # uint8 [F, 3, H, W] — chunked compressed pixels
│   │   └── meta.json               # fps, frames, resolution, title, duration
│   └── ...
│
├── indexes/
│   ├── visual.faiss                # IVF2048,Flat — CLIP visual embeddings
│   ├── aesthetic.faiss             # IVF1024,Flat — color/texture/luma vectors
│   ├── motion.faiss                # IVF1024,Flat — optical flow PCA vectors
│   ├── audio_visual.faiss          # IVF2048,Flat — cross-modal aligned space
│   └── frame_map.json              # FAISS int index → {movie_id, start_frame, end_frame}
│
├── models/
│   ├── audio_encoder.pt            # PhonkAudioEncoder
│   ├── audio_visual_proj.pt        # audio → AV aligned space projection
│   ├── compatibility_scorer.pt     # learned sequence compatibility
│   ├── vae_decoder.pt              # SD VAE decoder (frozen)
│   └── phonk_style_anchor.safetensors  # reference latent for style anchoring
│
└── db_config.json                  # index params, version, stats, movie registry
```

---

## 7. Index Architecture — Frame Level

The critical difference from v1: **indexes operate at the frame/window level, not the clip level**. Every 0.5-second window of every movie has an index entry. There are no pre-cut clips anywhere.

### Index 1 — Visual Semantic
```
Vector:     CLIP ViT-L/14 embedding [768-dim] of mean frame in window
Index type: IVF2048,Flat
Query with: Audio mood projection → visual space
            OR natural language → CLIP text encoder
Answers:    "What is happening at this moment in the movie?"
Example:    "dark empty street" → timestamps showing dark streets
```

### Index 2 — Aesthetic
```
Vector:     Color histogram + luminance curve + texture FFT [512-dim]
Index type: IVF1024,Flat
Query with: Audio mood projection → aesthetic space
Answers:    "How does this moment look and feel?"
Example:    Audio says dark aggressive → low luma, low saturation timestamps
```

### Index 3 — Motion / Kinetic
```
Vector:     PCA optical flow [256-dim]
Index type: IVF1024,Flat
Query with: Audio energy projection → motion space
Answers:    "How does this moment move?"
Example:    Heavy 808 → high magnitude motion timestamps
            Melodic sample → near-static or slow drift timestamps
```

### Index 4 — Audio-Visual Aligned
```
Vector:     Joint embedding [512-dim], both modalities projected to shared space
Index type: IVF2048,Flat
Query with: Audio latent → projection head → shared space
Answers:    "Which moments holistically match this audio character?"
Purpose:    Primary retrieval index. Others used for re-ranking.
```

### What an Index Entry Points To

Every entry in every index maps back to:

```json
{
  "movie_id": "blade_runner_2049",
  "start_frame": 84200,
  "end_frame": 84212,
  "window_duration_sec": 0.5,
  "has_dialogue": false,
  "has_text": false,
  "mean_motion_magnitude": 0.73,
  "dominant_luma": 0.18
}
```

Retrieval returns this. The pipeline then asks: "I need T seconds starting from frame 84200 — does it hold together?" That validation step is described in Section 9.

---

## 8. Audio Latent Encoder

The audio encoder translates music into a structured latent that the retrieval engine can use to query each index.

```python
class PhonkAudioEncoder(nn.Module):
    """
    Encodes an audio segment of arbitrary length into a PhonkLatent.
    Captures phonk-relevant editorial features, not just acoustic content.
    """

    def __init__(self):
        super().__init__()
        self.base = EnCodec()          # frozen pretrained base

        # Projection heads — trained on phonk audio-visual pairs
        self.energy_head    = MLP(base_dim, 256)   # → motion index space
        self.mood_head      = MLP(base_dim, 512)   # → aesthetic index space
        self.transient_head = MLP(base_dim, 128)   # → cut point locations
        self.bpm_head       = MLP(base_dim, 64)    # → tempo / motion speed
        self.av_proj_head   = MLP(base_dim, 512)   # → AV aligned space

    def forward(self, audio_waveform: Tensor) -> PhonkLatent:
        base = self.base(audio_waveform)
        return PhonkLatent(
            base       = base,
            energy     = self.energy_head(base),
            mood       = self.mood_head(base),
            transients = self.transient_head(base),
            bpm        = self.bpm_head(base),
            av         = self.av_proj_head(base),
        )


@dataclass
class PhonkLatent:
    base:       Tensor   # [1024] raw audio representation
    energy:     Tensor   # [256]  queries motion index
    mood:       Tensor   # [512]  queries aesthetic index
    transients: Tensor   # [128]  cut point signal
    bpm:        Tensor   # [64]   motion speed matching
    av:         Tensor   # [512]  queries AV aligned index
```

### What Each Head Captures

| Head | Dim | Captures | Used for |
|---|---|---|---|
| `energy` | 256 | Sub-bass weight, RMS intensity | Motion index query |
| `mood` | 512 | Dark/bright, aggressive/melodic spectrum | Aesthetic index query |
| `transients` | 128 | Snare hits, 808 impacts, beat locations | Mode 2 montage cut points |
| `bpm` | 64 | Tempo, rhythmic density | Motion speed matching |
| `av` | 512 | Holistic audio-visual character | Primary AV index query |

---

## 9. Retrieval Pipeline

Retrieval is the hot path. Input is a `PhonkLatent` plus a required duration `T`. Output is a timestamp range pointing into a stored movie.

```
INPUT
─────
  phonk_latent: PhonkLatent
  duration_needed: float          # seconds — set by audio segment length
  current_sequence: List[Range]   # already-placed segments, for compatibility
  mode: "continuous" | "montage"  # set by audio structure analysis


STEP 1 — Multi-index search
────────────────────────────
  av_hits       = av_index.search(phonk_latent.av, k=100)
  aes_hits      = aesthetic_index.search(phonk_latent.mood, k=100)
  motion_hits   = motion_index.search(phonk_latent.energy, k=100)

  # Union all hits, deduplicate by movie_id + timestamp proximity
  candidates = merge_and_dedup(av_hits, aes_hits, motion_hits)
  # Filter out dialogue and text overlay frames
  candidates = [c for c in candidates if not c.has_dialogue and not c.has_text]


STEP 2 — Coherence validation (continuous mode only)
─────────────────────────────────────────────────────
  For each candidate starting timestamp:
    segment = [candidate.start_frame  →  candidate.start_frame + T*fps]
    
    # Does this segment stay visually coherent for T seconds?
    # Check: no hard scene cuts within the segment
    # Check: aesthetic consistency doesn't break sharply mid-segment
    scene_breaks = detect_scene_breaks(segment, latents_mmap)
    aesthetic_drift = measure_aesthetic_drift(segment, aesthetic_index)
    
    candidate.coherence_score = 1.0 - (scene_breaks * 0.6 + aesthetic_drift * 0.4)

  # Discard low coherence candidates
  candidates = [c for c in candidates if c.coherence_score > 0.6]


STEP 3 — Compatibility re-rank
────────────────────────────────
  last_segment = current_sequence[-1] if current_sequence else None
  
  for c in candidates:
    c.compat_score = compatibility_scorer(
        last_segment,
        c,
        context=current_sequence
    ) if last_segment else 1.0


STEP 4 — Weighted final score
──────────────────────────────
  for c in candidates:
    c.final_score = (
        0.35 * c.av_score
      + 0.25 * c.aesthetic_score
      + 0.20 * c.motion_score
      + 0.10 * c.coherence_score
      + 0.10 * c.compat_score
    )

  best = max(candidates, key=lambda c: c.final_score)


OUTPUT
──────
  SegmentReference(
    movie_id    = best.movie_id,
    start_frame = best.start_frame,
    end_frame   = best.start_frame + int(T * fps),
    duration    = T,
    score       = best.final_score,
  )
  # Nothing is loaded yet. This is just a pointer.
```

---

## 10. Two Retrieval Modes

The audio structure determines which mode activates for each segment.

### Mode 1 — Continuous Pull

Used when the audio section is a sustained passage: melodic sample, atmospheric pad, slow buildup, long breakdown.

```
Audio: 5 seconds of slow melodic phonk sample
         ↓
Find best starting timestamp in movie
         ↓
Pull 5 uninterrupted seconds from there
         ↓
The scene plays through naturally
The footage has internal motion and continuity
```

```python
def continuous_pull(
    movie_id: str,
    start_frame: int,
    duration_sec: float,
    fps: float,
) -> SegmentReference:
    end_frame = start_frame + int(duration_sec * fps)
    return SegmentReference(movie_id, start_frame, end_frame)
```

### Mode 2 — Montage Assembly

Used when the audio has rapid transients: snare rolls, 808 hit sequences, rapid hi-hat patterns.

```
Audio: 8 snare hits in 2 seconds
         ↓
Find best individual frame/moment for each hit
Each pull is 0.2–0.5 seconds
Each pull is from wherever in the movie matches that beat's character
         ↓
Assemble rapid-fire sequence
The result is a classic phonk montage cut
```

```python
def montage_assembly(
    transient_timestamps: List[float],   # beat locations in audio (seconds)
    phonk_latents_per_beat: List[PhonkLatent],
    fps: float,
) -> List[SegmentReference]:
    segments = []
    
    for i, (beat_time, beat_latent) in enumerate(
        zip(transient_timestamps, phonk_latents_per_beat)
    ):
        # Duration of this micro-segment = gap to next beat
        if i + 1 < len(transient_timestamps):
            duration = transient_timestamps[i+1] - beat_time
        else:
            duration = 0.25  # default last segment
        
        # Find best single moment for this beat
        ref = retrieve_single_moment(beat_latent, duration)
        segments.append(ref)
    
    return segments
```

### Mode Selection Logic

```python
def select_mode(audio_segment: Tensor, phonk_latent: PhonkLatent) -> str:
    transient_density = count_transients(audio_segment) / duration(audio_segment)
    
    if transient_density > 3.0:       # more than 3 hits per second
        return "montage"
    elif phonk_latent.energy.norm() > 0.8 and transient_density > 1.5:
        return "montage"
    else:
        return "continuous"
```

---

## 11. GPU Streaming Bridge

This is where a `SegmentReference` (a pointer) becomes pixel tensors on the GPU. The entire operation stays on the GPU — no CPU round-trip.

```python
class GPUStreamingBridge:
    """
    Converts SegmentReferences into GPU pixel tensors.
    
    Two paths:
      Fast path: load segment latent → VAE decode on GPU
      Fallback:  load from pixels.zarr → transfer to GPU
    
    Default is fast path. Fallback used only if latent decode
    quality is insufficient for a specific segment.
    """

    def __init__(self, vae_decoder_path: str):
        self.vae = load_vae_decoder(vae_decoder_path).cuda().eval()
        for p in self.vae.parameters():
            p.requires_grad = False

    def load_segment(
        self,
        ref: SegmentReference,
        style_anchor: Optional[Tensor] = None,
        style_strength: float = 0.0,
    ) -> Tensor:                             # returns [T, 3, H, W] on GPU
        
        # Step 1: Memory-map the latent file — no full load
        latent_mmap = load_file(
            f"movies/{ref.movie_id}/latents.safetensors",
            device="cpu"         # mmap lives on CPU
        )

        # Step 2: Seek to segment — this is O(1), not a read
        segment_latent = latent_mmap[ref.start_frame : ref.end_frame]
        
        # Step 3: Transfer ONLY this segment to GPU
        # Size: ~3MB for 3 seconds at 512×512. Negligible.
        segment_latent = segment_latent.to("cuda", dtype=torch.float16)

        # Step 4: Optional style anchoring (in latent space — valid here)
        if style_anchor is not None and style_strength > 0:
            segment_latent = slerp(segment_latent, style_anchor, style_strength)

        # Step 5: VAE decode — stays on GPU, never touches CPU
        with torch.no_grad():
            segment_latent = segment_latent / 0.18215     # SD VAE scale
            pixel_frames = self.vae(segment_latent)       # GPU op
            pixel_frames = (pixel_frames / 2 + 0.5).clamp(0, 1)

        # pixel_frames: [T, 3, H, W] on GPU. Ready for shaders.
        return pixel_frames

    def load_segment_pair(
        self,
        ref_a: SegmentReference,
        ref_b: SegmentReference,
        style_anchor: Optional[Tensor] = None,
        style_strength: float = 0.0,
    ) -> Tuple[Tensor, Tensor]:
        frames_a = self.load_segment(ref_a, style_anchor, style_strength)
        frames_b = self.load_segment(ref_b, style_anchor, style_strength)
        return frames_a, frames_b
```

### VRAM at Any Given Moment

```
Active segment A:  [120, 3, 512, 512] float16  =  ~60MB
Active segment B:  [120, 3, 512, 512] float16  =  ~60MB
VAE decoder:                                   =  ~400MB
Shader models:                                 =  ~300MB
Working buffers:                               =  ~200MB
──────────────────────────────────────────────────────────
Total VRAM used:                               ~1020MB
```

Fits comfortably on any modern GPU with 4GB+ VRAM. The full movie is never in VRAM — only the 3-5 second window currently being processed.

---

## 12. Neural Shader Pipeline

Shaders receive `[T, 3, H, W]` pixel tensors from the GPU bridge. Every operation from this point is pixel-space. Every parameter is human-interpretable and real-time tweakable.

### Tier 1 — Neural Transition Shaders

These operate on two clips simultaneously. They need to see actual pixels to compute warp fields and blend masks. Audio transients drive the transition character.

```python
class NeuralTransitionShader(nn.Module):
    """
    Learns visually coherent transitions between two pixel segments.
    Driven by PhonkLatent.transients — high transient = hard cut with glitch,
    low transient = smooth warp dissolve.
    """

    def __init__(self):
        super().__init__()
        self.flow_net   = PWCNet()            # warp field between clips
        self.blend_net  = UNet(in_ch=7)       # per-pixel blend mask
        self.glitch_net = ConvNet(in_ch=3)    # phonk glitch artifacts

    def forward(
        self,
        frames_a: Tensor,            # [T_a, 3, H, W] — outgoing clip
        frames_b: Tensor,            # [T_b, 3, H, W] — incoming clip
        transient: Tensor,           # [128] PhonkLatent.transients
        n_transition_frames: int,
    ) -> Tensor:                     # [n_transition_frames, 3, H, W]

        last_a  = frames_a[-1]       # last frame of outgoing
        first_b = frames_b[0]        # first frame of incoming

        # Estimate spatial warp between the two clip boundaries
        flow = self.flow_net(last_a, first_b)

        transient_strength = transient.norm().item()
        t = torch.linspace(0, 1, n_transition_frames, device=frames_a.device)

        output = []
        for alpha in t:
            warped_a = warp(last_a, flow * (1 - alpha))
            warped_b = warp(first_b, -flow * alpha)

            # Blend mask learned from pixel content — not a fixed alpha
            blend_mask = self.blend_net(
                torch.cat([warped_a, warped_b, alpha.expand_as(warped_a)], dim=0)
            )

            frame = warped_a * blend_mask + warped_b * (1 - blend_mask)

            # Hard transient → add glitch artifact
            if transient_strength > 0.7:
                glitch = self.glitch_net(frame) * transient_strength * (1 - alpha)
                frame = (frame + glitch).clamp(0, 1)

            output.append(frame)

        return torch.stack(output)
```

### Tier 2 — Look Shaders

Applied to the full assembled sequence after transitions. Every parameter has a visual meaning.

```python
class PhonkLookShader(nn.Module):

    def forward(self, frames: Tensor, params: PhonkLookParams) -> Tensor:
        frames = shadow_crush(frames, crush=params.shadow_crush)
        frames = color_grade(frames, lut=params.color_lut)
        frames = frames + torch.randn_like(frames) * params.grain_strength
        if params.vhs_intensity > 0:
            frames = vhs_warp(frames, intensity=params.vhs_intensity)
        if params.chroma_aberration > 0:
            frames = chromatic_aberration(frames, offset=params.chroma_aberration)
        if params.vignette > 0:
            frames = apply_vignette(frames, strength=params.vignette)
        return frames.clamp(0, 1)


@dataclass
class PhonkLookParams:
    shadow_crush:       float = 0.15    # [0.0 – 0.5]   crush dark tones
    color_lut:          str   = "phonk_dark_v1"
    grain_strength:     float = 0.03    # [0.0 – 0.15]  organic film texture
    vhs_intensity:      float = 0.0     # [0.0 – 1.0]   VHS scan distortion
    chroma_aberration:  float = 0.0     # [0.0 – 3.0]   RGB channel offset
    vignette:           float = 0.3     # [0.0 – 1.0]   edge darkening
```

### Tier 3 — Audio Reactive Shaders

Frame-by-frame micro-effects driven by the raw audio waveform. These give the edit its "breathing" — the feeling that the visuals are physically responding to the music.

```python
class AudioReactiveShader(nn.Module):

    def forward(
        self,
        frames: Tensor,           # [T, 3, H, W]
        waveform: Tensor,         # [T * samples_per_frame]
        phonk_latent: PhonkLatent,
    ) -> Tensor:
        output = []

        for i, frame in enumerate(frames):
            frame_audio = waveform[i * spf : (i+1) * spf]

            rms     = frame_audio.pow(2).mean().sqrt()
            bass    = bandpass(frame_audio, 20, 120).pow(2).mean().sqrt()
            transient = phonk_latent.transients[i % len(phonk_latent.transients)]

            # Bass distortion — subtle geometric pulse on 808 hits
            if bass > 0.4:
                frame = barrel_distort(frame, strength=bass * 0.05)

            # Brightness flash on snare transients
            if transient > 0.8:
                frame = frame + torch.ones_like(frame) * 0.06 * transient

            # Overall energy drives subtle saturation
            frame = adjust_saturation(frame, factor=1.0 + rms * 0.3)

            output.append(frame.clamp(0, 1))

        return torch.stack(output)
```

### Full Shader Chain

```
pixel frames [T, 3, H, W] from GPU bridge
        ↓
NeuralTransitionShader      ← handles joins between segments
        ↓
PhonkLookShader             ← applies phonk aesthetic
        ↓
AudioReactiveShader         ← per-frame music response
        ↓
Output frames               → encode to H.264 only at export
                               never before
```

---

## 13. Style Anchoring

The only justified use of latent-space manipulation. When footage comes from multiple source films with different color grades and visual styles, style anchoring nudges all segments toward a shared aesthetic baseline *before* decode.

```
Problem:
  Segment A from Blade Runner 2049 — already dark and desaturated
  Segment B from a bright action film — completely wrong vibe

  The Look Shader can grade them, but it cannot change the
  fundamental scene character — the lighting, the shadow depth,
  the underlying texture of the image.

Solution:
  Before decoding, slerp both latents toward a phonk_anchor latent.
  The anchor was built from 20 reference clips that define the
  target phonk aesthetic.
  Segment A: 10% toward anchor (already close)
  Segment B: 40% toward anchor (needs more help)

  After decode, both clips share a visual language.
  Look Shader does the fine-tuning on top.
```

```python
def build_phonk_anchor(reference_segments: List[SegmentReference]) -> Tensor:
    """
    Build style anchor by averaging latents of reference segments
    that exemplify the target phonk aesthetic.
    """
    latents = []
    for ref in reference_segments:
        seg = load_file(f"movies/{ref.movie_id}/latents.safetensors")
        latents.append(seg[ref.start_frame : ref.end_frame].mean(0))  # [4, 64, 64]

    anchor = torch.stack(latents).mean(0)  # [4, 64, 64]
    save_file({"anchor": anchor}, "models/phonk_style_anchor.safetensors")
    return anchor


def compute_anchor_strength(segment_latent: Tensor, anchor: Tensor) -> float:
    """
    Far from anchor → pull harder.
    Close to anchor → minimal intervention.
    """
    mean_latent = segment_latent.mean(0).flatten().unsqueeze(0)
    similarity = F.cosine_similarity(mean_latent, anchor.flatten().unsqueeze(0))
    return ((1 - similarity.item()) * 0.5).clip(0, 0.5)
```

---

## 14. Compatibility Scorer

Makes retrieval sequence-aware. Answers: "Given the segments already placed, how well does this candidate follow the last one?"

```python
class ClipCompatibilityScorer(nn.Module):
    """
    Predicts how naturally segment_b follows segment_a in an edit.
    Trained contrastively. Improves via Neural Director blend loss feedback.
    """

    def __init__(self):
        super().__init__()
        self.encoder = SegmentEncoder()
        self.context_encoder = TransformerEncoder(d_model=512, n_layers=2)
        self.head = MLP(512 * 3, 1)

    def forward(
        self,
        ref_a: SegmentReference,
        ref_b: SegmentReference,
        history: List[SegmentReference],
    ) -> float:
        emb_a = self.encoder(ref_a)
        emb_b = self.encoder(ref_b)
        ctx   = self.context_encoder(torch.stack([self.encoder(r) for r in history[-4:]]))
        return torch.sigmoid(self.head(torch.cat([emb_a, emb_b, ctx], dim=-1))).item()
```

### Training Signal Sources

| Positive pairs | Negative pairs |
|---|---|
| Segments user kept adjacent | Segments user replaced |
| Low Neural Director blend loss | High blend loss |
| Matching motion direction | Opposing motion vectors |
| Smooth luma continuity | Hard luma discontinuity |
| Same film source, adjacent scenes | Random cross-film pairs |

---

## 15. Feedback Loop

The Neural Director (transition shader) generates a blend loss signal on every pair of segments it processes. This flows back asynchronously into the compatibility scorer, making retrieval improve with use.

```
1. Retrieval selects segment pair (A, B)
        ↓
2. NeuralTransitionShader processes A → B
   Outputs: transition frames + blend_loss scalar
        ↓
3. Log: (ref_a, ref_b, blend_loss, audio_context)
        ↓
4. Low blend_loss  → positive training pair (good match)
   High blend_loss → negative training pair (fought each other)
        ↓
5. Async background job: fine-tune compatibility_scorer on new pairs
        ↓
6. Future retrievals benefit from updated scorer
```

```python
def compute_blend_loss(
    transition: Tensor,     # [T_trans, 3, H, W]
    tail_a: Tensor,         # last 8 frames of segment A
    head_b: Tensor,         # first 8 frames of segment B
) -> float:
    temporal = temporal_consistency_loss(transition)
    start    = F.mse_loss(transition[0], tail_a[-1])
    end      = F.mse_loss(transition[-1], head_b[0])
    return (temporal + start + end).item()
```

---

## 16. Full Data Flow — End to End

```
USER INPUT
──────────
  phonk_track.mp3  +  instruction: "generate 30s edit from Blade Runner"


STEP 1 — Audio structure analysis
  Split track into segments by musical structure (librosa)
  Detect: intro / verse / drops / breakdowns
  Per segment: duration T, transient density, mode selection
  → N segments, each with duration and mode (continuous/montage)


STEP 2 — Audio encoding
  For each segment:
    phonk_latent = audio_encoder(segment_waveform)
  → N PhonkLatent objects


STEP 3 — Retrieval (per segment)
  For each (phonk_latent, duration T, mode):

    if mode == "continuous":
      ref = retrieve_continuous(phonk_latent, duration=T)
      # Returns SegmentReference(movie_id, start_frame, end_frame)

    if mode == "montage":
      refs = retrieve_montage(phonk_latent.transients, beat_grid)
      # Returns List[SegmentReference], one per beat


STEP 4 — GPU streaming (per segment)
  phonk_anchor = load_anchor("models/phonk_style_anchor.safetensors")

  for ref in all_refs:
    strength = compute_anchor_strength(ref, phonk_anchor)
    frames = bridge.load_segment(ref,
                                  style_anchor=phonk_anchor,
                                  style_strength=strength)
  # frames: [T*fps, 3, H, W] on GPU
  # Never more than active segment in VRAM at once


STEP 5 — Transition shaders
  for (seg_a, seg_b) in adjacent_pairs:
    transition = NeuralTransitionShader(
        seg_a[-8:], seg_b[:8],
        transient=phonk_latents[i].transients,
        n_transition_frames=8
    )
    blend_loss = compute_blend_loss(transition, seg_a[-8:], seg_b[:8])
    log_blend_loss_async(ref_a, ref_b, blend_loss)


STEP 6 — Assemble full sequence
  full = stitch([seg_a, trans_ab, seg_b, trans_bc, seg_c, ...])


STEP 7 — Look + reactive shaders
  full = PhonkLookShader(full, look_params)
  full = AudioReactiveShader(full, waveform, phonk_latents)


STEP 8 — Output
  if preview:
    encode 720p H.264 in RAM → stream to UI

  if export:
    encode target resolution H.264/HEVC → write to disk


STEP 9 — Async feedback (background, no latency impact)
  fine_tune_compatibility_scorer(blend_loss_log)
```

---

## 17. Memory & VRAM Budget

### Disk

| Asset | Size estimate |
|---|---|
| Full movie pixels.zarr (2hr) | ~180GB |
| Full movie latents.safetensors (2hr) | ~28GB |
| FAISS indexes (2hr film) | ~3–4GB |
| Models | ~2GB |

### RAM (always resident)

| Asset | Size |
|---|---|
| All FAISS indexes (2hr film) | ~3–4GB |
| frame_map.json | ~200MB |
| mmap handles (no data loaded) | negligible |

### GPU VRAM (peak, during shader pipeline)

| Asset | Size |
|---|---|
| Active segment A (3s decoded) | ~60MB |
| Active segment B (3s decoded) | ~60MB |
| VAE decoder | ~400MB |
| Transition shader | ~150MB |
| Look shader | ~50MB |
| Audio reactive shader | ~50MB |
| Working buffers | ~200MB |
| **Total** | **~970MB** |

Comfortably fits on 4GB+ VRAM. Full movie is never in VRAM. Only the 3-5 second active window is ever present.

---

## 18. Phonk-Specific Index Mappings

These define what "good retrieval" means for phonk. These relationships are what the audio encoder's projection heads must learn.

| Audio Character | Retrieval Target |
|---|---|
| Heavy 808 sub-bass | Dark clips, crushed shadows, low saturation |
| Snare crack / sharp transient | High optical flow magnitude — cut moment |
| Fast hi-hat pattern | Kinematic turbulence, chaotic motion index |
| Melodic sample | Warmer color temp, softer texture, slower motion |
| Drop detected | Scene complexity shift, motion direction change |
| Rising build | Accelerating motion magnitude over time |
| Silence / breakdown | Near-static clips, low motion energy |
| Vocal chop | Abstract / fragmented visual content |
| Phonk brass / flute | High contrast, gritty texture, urban setting |
| Reverb tail | Soft blur motion, trailing optical flow |

---

## 19. Implementation Roadmap

### Phase 0 — Storage Foundation (Week 1–2)
- [ ] Ingest pipeline: frame extraction → pixels.zarr + latents.safetensors
- [ ] Verify mmap seek performance on latents.safetensors
- [ ] Sliding window feature extraction (visual + aesthetic + motion)
- [ ] Build all four FAISS indexes on a single test film
- [ ] frame_map.json: FAISS int → (movie_id, start_frame, end_frame)

### Phase 1 — Retrieval (Week 3–4)
- [ ] PhonkAudioEncoder with librosa bootstrap heads
- [ ] Multi-index retrieval returning SegmentReference
- [ ] Coherence validation (scene break detection within segment)
- [ ] Mode selection logic (continuous vs montage)
- [ ] Retrieval latency benchmark — target < 100ms

### Phase 2 — GPU Streaming Bridge (Week 5)
- [ ] GPUStreamingBridge: mmap seek → GPU transfer → VAE decode
- [ ] Measure VRAM usage — verify < 1GB peak
- [ ] Verify pixel output quality vs. direct pixel load
- [ ] Benchmark segment load latency — target < 50ms

### Phase 3 — Shader Pipeline (Week 6–8)
- [ ] NeuralTransitionShader (start with optical flow warp only)
- [ ] PhonkLookShader (shadow crush, grain, grade)
- [ ] AudioReactiveShader (bass pulse, transient flash)
- [ ] Full end-to-end test: audio → retrieval → stream → shade → frames

### Phase 4 — Style Anchoring (Week 9)
- [ ] Build phonk_style_anchor from reference segments
- [ ] Integrate anchor strength into GPU bridge
- [ ] A/B eval: anchored vs unanchored visual consistency

### Phase 5 — Compatibility & Feedback (Week 10–12)
- [ ] ClipCompatibilityScorer bootstrap with heuristic pairs
- [ ] compute_blend_loss integration in transition shader
- [ ] Async feedback logging pipeline
- [ ] First contrastive fine-tune pass on compatibility scorer

### Phase 6 — Refinement
- [ ] Fine-tune audio encoder on real editorial feedback
- [ ] Expand Look Shader library
- [ ] Temporal coherence across full 30s+ edits
- [ ] Real-time preview path (720p, < 200ms latency)

---

## Appendix — Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Movie stored as | Whole file, never pre-cut | Audio decides duration and start point |
| Pixel storage | pixels.zarr chunked uint8 | Compressed, random-access by chunk |
| Latent storage | latents.safetensors mmap'd | Seek without loading, GPU-direct transfer |
| Index granularity | 0.5s sliding windows, 0.25s stride | Fine enough for beat-level retrieval |
| Index backend | FAISS IVF in RAM | Always-resident, microsecond search |
| VAE | SD VAE frozen | Known quality, swappable |
| GPU segment size | 3–5 seconds at a time | VRAM stays under 1GB at all times |
| Latent manipulation | Style anchoring only | Only operation with predictable visual outcome |
| Shader input | Pixel tensors always | Interpretable, tweakable, artistically grounded |
| Training signal | Blend loss from transition shader | Self-improving from actual edit quality |

---

*Svara Architecture Document v2 — internal reference*
*Supersedes v1 entirely. Do not use v1.*
