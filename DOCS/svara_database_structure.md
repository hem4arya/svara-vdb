# Svara Video Database — Detailed Structure

---

## What the Database Actually Is

The Svara database is not a collection of clips. It is not a folder of video files. It is not a traditional SQL or NoSQL database.

It is a **seekable tensor archive plus a search index**.

The movie goes in whole. The index knows what every moment in that movie looks and feels like. When you ask for footage, the database gives you a timestamp. You seek to that timestamp and pull exactly as many frames as you need. The movie is never cut. Never rearranged. Never pre-processed into clips.

---

## Disk Layout

```
svara_db/
│
├── movies/
│   └── {movie_id}/
│       ├── latents.safetensors
│       ├── pixels.zarr/
│       └── meta.json
│
├── indexes/
│   ├── visual.faiss
│   ├── aesthetic.faiss
│   ├── motion.faiss
│   ├── audio_visual.faiss
│   └── frame_map.json
│
└── db_config.json
```

That's the entire database. Two folders. Let's go through every file in detail.

---

## movies/{movie_id}/

Every ingested film gets its own folder. The `movie_id` is a slug — `blade_runner_2049`, `akira_1988`, etc. Inside it are exactly three things.

---

### 1. latents.safetensors

```
Shape:    [total_frames, 4, 64, 64]
Dtype:    float16
Size:     ~28GB for a 2-hour film at 24fps
```

This is the entire film encoded into VAE latent space. Every frame, sequentially, as a 4-channel 64×64 tensor.

**Why this exists:**

Raw pixel frames for a 2-hour film are ~450GB. That is too large to work with efficiently. The VAE encoder compresses each frame 8× spatially and from 3 channels (RGB) to 4 channels (latent), resulting in ~28GB. This is small enough to memory-map.

**What memory-mapping means:**

When the database opens this file, it does not read it. It maps it. The operating system registers the file as a virtual memory region. When you access frame 84,200, the OS reads only that frame's bytes off disk — nothing else. Seeking to any frame is effectively free.

```python
# What seeking looks like in practice
latent_mmap = load_file("movies/blade_runner_2049/latents.safetensors")

# Seek to frame 84200, pull 72 frames (3 seconds at 24fps)
# This reads ~3MB off disk. Nothing else.
segment = latent_mmap[84200 : 84272]   # shape: [72, 4, 64, 64]
```

**What this file is used for:**

- Loading the active segment to GPU for decoding into pixels
- Style anchoring — interpolating a segment's latents toward a reference before decode
- Nothing else. The shaders never see this file. The indexes never read from it at query time.

---

### 2. pixels.zarr/

```
Shape:    [total_frames, 3, H, W]
Dtype:    uint8
Chunks:   [120, 3, H, W]   (120 frames = 5 seconds at 24fps)
Compression: Blosc2 + lz4
Size:     ~180GB for a 2-hour film at 512×512
```

This is the entire film as raw pixel frames, chunked and compressed on disk.

**Why this exists alongside latents:**

The VAE decode produces good quality but not perfect quality. For certain shots — fine text, hard edges, very specific color gradients — decoding from latent introduces subtle artifacts. The pixel zarr is the fallback: if a specific segment is flagged as quality-sensitive, the bridge can load raw pixels instead of decoding from latent.

In practice, most retrievals use the latent path. The pixel zarr is a safety net.

**Why Zarr specifically:**

Zarr stores data in fixed-size chunks. A chunk is 120 frames = 5 seconds. When you request frames 84200 to 84272, Zarr reads exactly the chunks that contain those frames and decompresses only those. No full-file scan. Random access is efficient.

```python
import zarr
pixels = zarr.open("movies/blade_runner_2049/pixels.zarr", mode="r")

# Pull 72 frames starting at 84200
# Zarr reads and decompresses exactly the relevant chunks
segment = pixels[84200 : 84272]   # numpy array [72, 3, H, W] uint8
```

**What this file is used for:**

- Fallback pixel loading when latent decode quality is insufficient
- Not used in the standard retrieval path

---

### 3. meta.json

```json
{
  "movie_id": "blade_runner_2049",
  "title": "Blade Runner 2049",
  "source_file": "blade_runner_2049.mp4",
  "fps": 24.0,
  "total_frames": 172800,
  "duration_sec": 7200.0,
  "resolution": [512, 512],
  "original_resolution": [3840, 2160],
  "ingest_timestamp": "2026-05-20T14:30:00Z",
  "vae_model": "sd-vae-ft-mse",
  "latent_scale_factor": 0.18215
}
```

Bookkeeping. The database reads this to know how to interpret the latent and pixel files.

---

## indexes/

The indexes are what make the database searchable. They live in RAM during operation — always loaded, always resident. They contain no pixel data, no latent data. They contain only compact feature vectors and pointers back to timestamps.

---

### How Indexing Works Conceptually

At ingest time, the pipeline slides a 0.5-second window across the entire film with 0.25-second stride. For every window position, it extracts feature vectors describing what that moment looks like, feels like, and how it moves. Those vectors go into the FAISS indexes. The window's position — which movie, which frames — goes into the frame_map.

```
Film: 172,800 frames
Window: 12 frames (0.5s at 24fps)
Stride: 6 frames (0.25s)
Windows generated: ~28,800

Each window → 4 feature vectors → 4 FAISS index entries
Each entry → points to frame_map → movie_id + start_frame + end_frame
```

---

### visual.faiss

```
Vector dim:   768
Index type:   IVF2048,Flat
Entries:      ~28,800 per 2-hour film
RAM size:     ~80MB per film
```

**What the vector represents:**

CLIP ViT-L/14 embedding of the mean frame of the window. CLIP was trained on image-text pairs so this vector captures the semantic content of the scene — what objects, settings, and subjects are visible.

**What queries against this index answer:**

*"What is happening in this moment?"*

A dark rain-soaked alley → vectors near other dark urban scenes. A car chase → vectors near other high-motion vehicle scenes. A face in close-up → vectors near other portrait frames.

**Example query:**

```python
# Audio latent projected to visual space
query_vec = visual_proj(audio_latent.mood)   # [768]

# Find 100 windows that look like what this audio mood suggests
distances, indices = visual_index.search(query_vec.reshape(1, -1), k=100)
```

---

### aesthetic.faiss

```
Vector dim:   512
Index type:   IVF1024,Flat
Entries:      ~28,800 per 2-hour film
RAM size:     ~60MB per film
```

**What the vector represents:**

A concatenation of three hand-crafted features:

```
Color histogram (Lab space, 32 bins per channel) → [96]
Mean luminance per frame in window              → [W=12] → projected to [64]
FFT magnitude spectrum of texture               → [352]
─────────────────────────────────────────────────────────
Total                                           → [512]
```

Color histogram in Lab space captures the perceptual color distribution — how saturated, how warm or cool, how dark or bright the scene is — in a way that matches how humans perceive color difference.

Luminance per frame captures the brightness curve across the window — does it start bright and go dark, or hold steady, or flash?

Texture FFT captures the spatial frequency content of the image — is the scene full of fine detail (film grain, rain, debris) or smooth and clean (minimal, sparse)?

**What queries against this index answer:**

*"How does this moment look and feel?"*

Crushed shadows and desaturated → vectors near other dark low-saturation windows. Warm golden tones → vectors near other warm scenes. Noisy grainy texture → vectors near other high-grain moments.

**Example query:**

```python
query_vec = aesthetic_proj(audio_latent.mood)   # [512]
distances, indices = aesthetic_index.search(query_vec.reshape(1, -1), k=100)
```

---

### motion.faiss

```
Vector dim:   256
Index type:   IVF1024,Flat
Entries:      ~28,800 per 2-hour film
RAM size:     ~30MB per film
```

**What the vector represents:**

RAFT optical flow computed between every consecutive frame pair in the window, then PCA-compressed to 256 dimensions.

Optical flow is a dense vector field — for every pixel in a frame it says "this pixel moved X pixels right and Y pixels down to reach the next frame." This captures the full motion character of a scene. PCA compression discards fine detail and preserves the editorial-relevant features:

```
Mean flow magnitude  →  how fast things are moving overall
Flow direction       →  which way things are moving (left pan, up tilt, etc.)
Flow turbulence      →  chaotic motion vs smooth motion
Spatial flow pattern →  foreground vs background motion difference
```

**What queries against this index answer:**

*"How does this moment move?"*

High magnitude chaotic flow → near other fast action windows. Slow smooth rightward pan → near other slow panning scenes. Near-zero flow → near static shots.

**Example query:**

```python
query_vec = motion_proj(audio_latent.energy)   # [256]
distances, indices = motion_index.search(query_vec.reshape(1, -1), k=100)
```

---

### audio_visual.faiss

```
Vector dim:   512
Index type:   IVF2048,Flat
Entries:      ~28,800 per 2-hour film
RAM size:     ~60MB per film
```

**What the vector represents:**

A joint embedding where audio and video are projected into the same 512-dimensional space using a cross-modal alignment model. The idea: a heavy bass-drop and a fast car explosion should be close in this space. A gentle melodic sample and a slow foggy aerial shot should be close.

This is the primary retrieval index. The other three (visual, aesthetic, motion) are used for re-ranking after candidates are found here.

At ingest time, since the movie has no associated phonk audio, the video-side vectors are generated by encoding each window visually and projecting it to the shared space via a learned visual-to-shared projection head.

At query time, the audio latent is projected to the same shared space via an audio-to-shared projection head. The search finds windows whose visual character matches the audio character holistically.

**What queries against this index answer:**

*"Which moments holistically match the overall character of this audio?"*

This is a coarser but more holistic match than the other three indexes separately.

---

### frame_map.json

```json
{
  "0": {
    "movie_id": "blade_runner_2049",
    "start_frame": 0,
    "end_frame": 12,
    "has_dialogue": false,
    "has_text": false,
    "mean_motion_magnitude": 0.12,
    "dominant_luma": 0.31
  },
  "1": {
    "movie_id": "blade_runner_2049",
    "start_frame": 6,
    "end_frame": 18,
    "has_dialogue": false,
    "has_text": false,
    "mean_motion_magnitude": 0.14,
    "dominant_luma": 0.29
  },
  ...
  "28799": {
    "movie_id": "blade_runner_2049",
    "start_frame": 172788,
    "end_frame": 172800,
    "has_dialogue": false,
    "has_text": true,
    "mean_motion_magnitude": 0.02,
    "dominant_luma": 0.05
  }
}
```

**What this is:**

FAISS returns integer indices. Those integers mean nothing on their own. The frame_map translates every FAISS integer index into the actual location in the movie it points to.

Entry `"8421"` in the frame_map means: "FAISS index entry 8421 corresponds to frames 50526 to 50538 of blade_runner_2049."

**The two filter flags:**

`has_dialogue` — True if a face with lip movement was detected in this window. For phonk editing, talking-head frames are almost always wrong retrievals. These are filtered out at query time by default.

`has_text` — True if on-screen text was detected (subtitles, credits, title cards). Also filtered by default.

Both can be overridden — sometimes a silent close-up face or a title card is exactly what a specific moment needs — but the default filter removes them.

---

### db_config.json

```json
{
  "version": "2.0",
  "window_size_frames": 12,
  "window_stride_frames": 6,
  "vae_model": "sd-vae-ft-mse",
  "latent_dim": [4, 64, 64],
  "clip_model": "ViT-L/14",
  "visual_dim": 768,
  "aesthetic_dim": 512,
  "motion_dim": 256,
  "av_dim": 512,
  "movies": ["blade_runner_2049", "akira_1988"],
  "total_index_entries": 57600,
  "created": "2026-05-20T14:30:00Z"
}
```

Global configuration. The retrieval engine reads this on startup to know what indexes to load and how to interpret them.

---

## What a Query Looks Like Against This Structure

To make it concrete — this is what happens when the audio asks the database for footage:

```
1. Audio latent projected to 4 query vectors:
      av_query        [512]  → audio_visual.faiss
      mood_query      [512]  → aesthetic.faiss
      energy_query    [256]  → motion.faiss
      visual_query    [768]  → visual.faiss

2. FAISS search — all in RAM, takes ~2ms:
      av_index.search(av_query, k=100)       → 100 int indices
      aesthetic_index.search(mood_query, k=100)   → 100 int indices
      motion_index.search(energy_query, k=100)    → 100 int indices

3. Translate int indices via frame_map:
      index 8421 → blade_runner_2049, frames 50526–50538
      index 2204 → blade_runner_2049, frames 13224–13236
      ...

4. Filter:
      Remove entries where has_dialogue = true
      Remove entries where has_text = true

5. Validate (for continuous mode):
      For each candidate start_frame:
        Does the next T seconds of footage stay coherent?
        Any hard scene breaks inside that window?

6. Re-rank by combined score

7. Return best result:
      SegmentReference(
          movie_id    = "blade_runner_2049",
          start_frame = 50526,
          end_frame   = 50526 + T*fps
      )
```

The database's job ends here. It returned a pointer. The GPU bridge will use that pointer to seek into latents.safetensors and load exactly those frames.

---

## Size Summary — One 2-Hour Film

| File | Size | Lives in |
|---|---|---|
| latents.safetensors | ~28GB | Disk, mmap'd |
| pixels.zarr | ~180GB | Disk, chunked |
| meta.json | <1KB | Disk |
| visual.faiss | ~80MB | RAM |
| aesthetic.faiss | ~60MB | RAM |
| motion.faiss | ~30MB | RAM |
| audio_visual.faiss | ~60MB | RAM |
| frame_map.json | ~15MB | RAM |
| **Disk total** | **~208GB** | |
| **RAM total** | **~245MB** | |
| **GPU VRAM (active segment)** | **~3MB latent, ~50MB decoded pixels** | |

---

## The Core Property

At no point does the database hold a "clip". It holds a movie and an index over that movie. The clip comes into existence only when the audio says "I need T seconds starting here" — and even then it is not stored. It is streamed, used, and discarded. The database is always just the movie and the map.
