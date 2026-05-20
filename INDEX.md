# INDEX.md — Svara VDB Codebase Map
# Every file listed with: path | responsibility | entry point | imports from | imported by

## svara_core/

| File | Responsibility | Entry Point | Imports From | Imported By |
|------|---------------|-------------|--------------|-------------|
| `svara_core/types.py` | Defines all shared dataclasses and Pydantic models (SegmentReference, PhonkLatent, SceneEntry, etc.) | n/a (data definitions only) | pydantic | svara_vdb/*, svara_core/* |
| `svara_core/imagebind_encoder.py` | Encodes audio, image, and text into a unified 1024-dim embedding space via ImageBind | `ImageBindEncoder` | imagebind, torch, torchaudio | svara_vdb/ingest.py, svara_vdb/database.py |
| `svara_core/aesthetic_extractor.py` | Extracts 512-dim aesthetic vector from video frames using Lab histogram + luma + FFT | `AestheticExtractor.__call__` | numpy | svara_vdb/ingest.py |
| `svara_core/motion_extractor.py` | Extracts 256-dim motion vector from video frames using RAFT optical flow + PCA | `MotionExtractor.__call__` | torch, torchvision, sklearn | svara_vdb/ingest.py |

## svara_vdb/

| File | Responsibility | Entry Point | Imports From | Imported By |
|------|---------------|-------------|--------------|-------------|
| `svara_vdb/config.py` | Defines all on-disk config and metadata Pydantic models (DatabaseConfig, MovieMeta, etc.) | n/a (data definitions only) | pydantic | svara_vdb/* |
| `svara_vdb/storage.py` | Provides seekable read/write access to latent (safetensors mmap) and pixel (zarr) archives | `LatentArchive.seek`, `PixelArchive.seek` | zarr, numcodecs, safetensors, numpy | svara_vdb/ingest.py, svara_vdb/retrieval.py |
| `svara_vdb/scene_memory.py` | Detects shot boundaries and manages the coarse scene-level FAISS index | `SceneMemory.search` | faiss, svara_vdb/config.py | svara_vdb/ingest.py, svara_vdb/retrieval.py |
| `svara_vdb/ingest.py` | Runs the full 9-stage ingest pipeline for one movie | `Ingester.ingest` | svara_core/*, svara_vdb/config.py, svara_vdb/storage.py, svara_vdb/scene_memory.py | svara_vdb/database.py |
| `svara_vdb/retrieval.py` | Runs 3-stage retrieval (scene → window → score) and returns a SegmentReference | `Retrieval.retrieve` | faiss, svara_core/types.py, svara_vdb/scene_memory.py | svara_vdb/database.py |
| `svara_vdb/database.py` | Public API: ingest movies and query with audio waveforms | `SvaraDatabase.query_audio` | svara_core/*, svara_vdb/ingest.py, svara_vdb/retrieval.py | external callers |

## svara_vdb/narrative/

| File | Responsibility | Entry Point | Imports From | Imported By |
|------|---------------|-------------|--------------|-------------|
| `svara_vdb/narrative/transcriber.py` | Produces transcript.json via SRT parse, embedded subtitle extraction, or WhisperX fallback | `Transcriber.run` | whisperx (optional), subprocess | svara_vdb/ingest.py |
| `svara_vdb/narrative/diarizer.py` | Assigns speaker labels to transcript segments via pyannote diarization by timestamp overlap | `Diarizer.run` | pyannote.audio (optional) | svara_vdb/ingest.py |
| `svara_vdb/narrative/face_id.py` | Maps diarized SPEAKER_XX labels to character names by matching ArcFace face embeddings | `FaceIdentifier.run` | insightface (optional), subprocess | svara_vdb/ingest.py |
| `svara_vdb/narrative/relation_extractor.py` | Extracts character relationships from dialogue using Phi-3-mini (4-bit) with rule-based fallback | `RelationExtractor.run` | transformers, bitsandbytes (optional) | svara_vdb/ingest.py |
| `svara_vdb/narrative/character_graph.py` | Stores and queries a character identity and relationship graph for a movie | `CharacterGraph.load` | svara_vdb/config.py | svara_vdb/ingest.py, svara_vdb/retrieval.py |

## Root

| File | Purpose |
|------|---------|
| `try.py` | Dedicated test script — overwritten each session, never committed |
| `INDEX.md` | This file — codebase map, always kept up to date |
| `.agent/rules/rules.md` | AI session rules |
| `ImageBind/` | Cloned facebookresearch/ImageBind repo |
| `.venv/` | Python virtual environment |
