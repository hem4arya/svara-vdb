# Svara VDB — Neural Video Database

> Math-first cinematic retrieval engine. Give it audio, get back a timestamp.

Svara VDB is the database half of the **Svara** system (the other half is Phonk Editor, coming later).  
It ingests movies and makes them semantically searchable — not by tags or metadata, but by pure audio-visual math.

---

## How it works

```
Audio clip → ImageBind [1024] → 3-stage FAISS retrieval → SegmentReference (movie_id, start_frame, end_frame)
```

**Unified embedding space:** [Meta ImageBind](https://github.com/facebookresearch/ImageBind) maps audio, video frames, and text into the same 1024-dim vector space. A phonk drop and the cinematic frame it belongs to are neighbours in this space.

**Three retrieval stages:**
1. **Scene Memory** — coarse FAISS search over scene-level embeddings (~0.1ms)
2. **Window Search** — fine FAISS search within matching scenes (~1ms)
3. **Weighted Scoring** — AV similarity + aesthetic match + motion energy + temporal coherence

**Narrative Intelligence** — the database also understands *who is in the scene*:
- Subtitle/SRT parsing → speaker labelling
- Pyannote speaker diarization (optional)
- InsightFace face→speaker identity mapping (optional)
- Phi-3-mini relationship extraction → character graph
- Dialogue FAISS index (SBERT embeddings)

---

## Architecture

```
svara_core/
├── types.py                  # Shared dataclasses (SegmentReference, PhonkLatent, ...)
├── imagebind_encoder.py      # ImageBind: audio/image/text → [1024]
├── aesthetic_extractor.py    # Lab histogram + luma + FFT → [512]
└── motion_extractor.py       # RAFT optical flow + PCA → [256]

svara_vdb/
├── database.py               # Public API: ingest() and query_audio()
├── ingest.py                 # 9-stage ingest pipeline
├── retrieval.py              # 3-stage retrieval → SegmentReference
├── scene_memory.py           # TransNetV2 scene detection + scene FAISS index
├── storage.py                # Latent archive (mmap safetensors) + pixel store (numpy mmap)
├── config.py                 # Pydantic v2 config and metadata models
└── narrative/
    ├── transcriber.py        # SRT → embedded subs → WhisperX fallback
    ├── diarizer.py           # Pyannote speaker diarization
    ├── face_id.py            # InsightFace ArcFace face→speaker mapping
    ├── relation_extractor.py # Phi-3-mini relationship extraction + rule-based fallback
    └── character_graph.py    # Character identity + relationship graph
```

---

## Quickstart

```bash
git clone --recurse-submodules https://github.com/hem4arya/svara-vdb.git
cd svara-vdb
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio faiss-cpu safetensors zarr numpy \
            scikit-learn soundfile pillow pydantic sentence-transformers
cd ImageBind && pip install -r requirements.txt && pip install -e . && cd ..
```

```python
from svara_vdb.database import SvaraDatabase

db = SvaraDatabase("./svara_db", device="cuda")
db.ingest("blade_runner_2049.mp4", subtitle_path="blade_runner.srt")

import torchaudio
waveform, sr = torchaudio.load("phonk_drop.wav")
result = db.query_audio(waveform, sr, duration=3.0, mode="montage")
print(result)  # SegmentReference(movie_id='blade_runner_2049', frames=84200–84272, ...)
```

---

## Hardware

Designed for **RTX 3060 (12GB VRAM)**. Peak VRAM during ingest ~4.5GB (ImageBind). Retrieval runs on CPU after indexes are built.

---

## Philosophy

- **Math over words** — no text prompts by default. Audio is the query.
- **Text is dormant, not absent** — mix a text embedding into the audio query vector anytime.
- **Local first** — no cloud, no API keys, no internet after setup (except optional HuggingFace model downloads).
- **Modular optional deps** — pyannote/insightface/Phi-3 all fail gracefully if not installed.

---

## Status

| Component | Status |
|---|---|
| ImageBind unified encoding | ✅ |
| 9-stage ingest pipeline | ✅ |
| 3-stage FAISS retrieval | ✅ |
| Narrative intelligence (transcription/diarization/relations) | ✅ |
| VAE latent storage (diffusers) | 🔜 install diffusers |
| TransNetV2 scene detection | 🔜 install transnetv2-pytorch |
| Phi-3 relationship extraction | 🔜 install transformers + bitsandbytes |

---

*Svara is Sanskrit for "sound" or "note". The database remembers movies the way a musician remembers a song — not frame by frame, but by the feeling of the moment.*
