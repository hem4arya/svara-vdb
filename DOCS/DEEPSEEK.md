VDB: Video Database for Multimodal Semantic Retrieval
Technical Plan – Principal Architect’s Design

1. System Architecture Overview
   VDB is designed as a decoupled, event-driven microservices platform that separates ingestion, extraction, indexing, and query serving. All components communicate via asynchronous message queues (Apache Kafka) and expose REST/gRPC APIs for control plane operations.

text
┌─────────────┐ ┌──────────────┐ ┌─────────────────┐ ┌──────────────┐
│ Agent │────▶│ Query API │────▶│ Query Engine │────▶│ Vector DB │
└─────────────┘ └──────────────┘ │ (Planner + │ │ & Metadata │
│ Executor) │ │ Store │
└─────────────────┘ └──────────────┘
▲ ▲
│ │
┌─────────────┐ ┌──────────────┐ ┌─────────────┴────┐ ┌──────┴──────┐
│ Ingest │────▶│ Orchestrator │────▶│ Feature │────▶│ Raw Media │
│ API │ │ (DAG Runner) │ │ Extractors │ │ Store │
└─────────────┘ └──────────────┘ └──────────────────┘ └─────────────┘
Key components:

Ingest API – Accepts video uploads (presigned URLs, streaming), triggers processing workflows.

Orchestrator – Manages directed acyclic graph (DAG) of extraction tasks; uses Apache Airflow or Temporal for reliability.

Feature Extractors – Stateless workers (Kubernetes jobs) each responsible for one modality (ASR, diarization, object detection, etc.). Scales horizontally.

Storage Layer:

Raw video → Object store (S3/GCS) with CDN for streaming previews.

Metadata & annotations → PostgreSQL (partitioned by video, with JSONB for unstructured attributes).

Vector embeddings → Specialized vector database (Qdrant/Weaviate) with metadata filtering.

Temporal indexes → PostgreSQL range indexes + Redis sorted sets for fast interval lookups.

Query Engine – Accepts natural language or structured queries, performs semantic search across embeddings, fuses results with temporal logic, and returns timestamp‑accurate segments.

Agent API – Thin layer that translates agent tool calls into internal query format; supports function‑calling patterns (OpenAI, Anthropic).

2. Ingestion Pipeline
   2.1 Submission & Validation

Client submits video via multipart upload or provides URL (S3, HTTP).

System validates format, duration, resolution; stores raw media in object store with a unique video_id.

A message is published to ingest.completed Kafka topic.

2.2 Job Orchestration

Orchestrator listens to ingest.completed, builds a DAG of extraction tasks based on video length and required modalities.

DAG includes parallel branches: audio pipeline, visual pipeline, metadata extraction (codec, duration, etc.).

Task dependencies: e.g., face recognition requires face detection; speaker diarization requires audio track.

Each task is idempotent; intermediate results are written to shared metadata store.

2.3 Media Handling

For long videos, the orchestrator may segment the video into chunks (e.g., 5‑minute clips) to parallelize processing.

Chunk boundaries are recorded; final results are reassembled during indexing.

3. Processing & Feature Extraction Layers
   All extractors output time‑aligned annotations (start_ms, end_ms, confidence, payload). Payloads are JSON‑serializable and follow a common schema.

Modality Model / Approach Output
Audio
ASR Whisper (large‑v3) Word‑level timestamps, text, confidence
Speaker Diarization pyannote.audio / ECAPA‑TDNN Speaker ID per segment, voice embeddings
Acoustic Events YAMNet / AudioSet Sound events (applause, car horn, etc.) + timestamps
Visual
Object Detection YOLOv8 / DETR Bounding boxes, class labels, timestamps (per frame)
Face Detection / Recog RetinaFace + ArcFace Face locations, embeddings, identity (if gallery available)
Action Recognition VideoMAE / TimeSformer Action classes (walking, running, looking) per clip
Scene Classification Places365 / CLIP Environment type (kitchen, street, office)
Optical Character Rec PaddleOCR / TrOCR Text in frames, bounding boxes, timestamps
Temporal
Scene Boundary PySceneDetect (content‑based) Shot/scene transitions
Keyframe Extraction Histogram diff + uniform sampling Representative frames for embedding
Embedding
Text (transcript) Sentence‑BERT / instructor‑xl Dense vector per sentence
Visual (frame) CLIP ViT‑L/14 / DINOv2 Dense vector per keyframe
Audio (segment) CLAP / Wav2CLIP Dense vector per audio segment
Multimodal Fusion Late fusion / cross‑attention (optional) Combined embedding (e.g., for moments with dialogue+action)
Design decisions:

Each extractor runs in its own container; models are downloaded at startup or baked into images.

Extractors read video chunks directly from object store (signed URLs) to avoid local copies.

Results are streamed to Kafka topics (annotations.asr, annotations.objects, etc.) for downstream indexing.

Confidence thresholds are configurable per deployment to balance recall vs precision.

4. Storage Design
   4.1 Raw Media

Object store (AWS S3 / GCS) – bucket per tenant or environment.

Retention policy: short‑term for processing, long‑term cold storage if needed.

Videos are immutable after ingestion; updates are new versions.

4.2 Metadata & Annotations

PostgreSQL 15+ with TimescaleDB extension for time‑series optimizations.

Tables:

videos: video_id, duration, resolution, codec, etc.

segments: segment_id, video_id, start_ms, end_ms, type (shot, scene, event), attributes (JSONB).

annotations: id, video_id, start_ms, end_ms, modality, payload (JSONB).

entities: entity_id, label, canonical_id (for faces/objects), embedding (optional).

Indexes: (video_id, start_ms) range queries, GIN indexes on payload JSONB for key‑value lookups.

Why PostgreSQL? – Strong consistency, range types (tsrange), support for temporal queries, and easy integration with vector DB via foreign data wrappers.

4.3 Vector Embeddings

Qdrant (preferred for built‑in payload filtering and high performance) or Weaviate.

Collections:

text_embeddings: payload includes video_id, start_ms, end_ms, speaker_id, text.

visual_embeddings: payload includes video_id, timestamp_ms (point), frame_index, objects_present.

audio_embeddings: payload includes video_id, start_ms, end_ms, event_type.

multimodal_embeddings: optional fused representations.

Indexing: HNSW (ef_construct=200, M=16) for approximate nearest neighbor search.

Partitioning: By video_id or time‑based sharding (e.g., week) for large‑scale deployments.

4.4 Temporal Indexes

Redis with sorted sets (key = video:{video_id}:timestamps, score = timestamp) for ultra‑fast membership tests.

PostgreSQL range indexes on annotations table for complex temporal joins (e.g., “object X before speech Y”).

Pre‑computed materialized views for frequent query patterns (e.g., all car appearances).

5. Video Decomposition Strategy
   5.1 Segmentation Hierarchy
   Videos are hierarchically decomposed into temporal units:

Frames – atomic units (e.g., every 1s for embedding, but detection runs on all frames).

Shots – contiguous frames with no editing cuts (detected via histogram differences).

Scenes – semantically coherent groups of shots (detected via CLIP similarity or color layout).

Events – higher‑level temporal intervals derived from annotations (e.g., “person enters car”).

Custom Segments – user‑defined via query (e.g., all timestamps where confusion is detected).

5.2 Temporal Alignment

All annotations are normalized to milliseconds since start (using video timebase).

For chunked processing, global offset is added to each local timestamp.

A central timeline registry stores the mapping from video_id to chunk boundaries, ensuring accurate reassembly.

5.3 Synchronization Across Modalities

Visual detections are anchored to frame timestamps.

Audio annotations are aligned to the same timeline via ffmpeg’s aresample.

Cross‑modal events (e.g., “speaker looks at object”) are created by temporal intersection of relevant annotations (e.g., face detection + object detection within 1s).

This is performed as a post‑processing step using Apache Spark (or Flink) for large‑scale joins.

6. Embedding & Indexing
   6.1 Embedding Generation

Text embeddings – computed for each transcript sentence (or sliding window of 3 sentences) using instructor-xl. Stored with start/end timestamps.

Visual embeddings – computed on keyframes (I‑frames + every 30 frames) using CLIP ViT‑L. Each embedding is stored with timestamp_ms.

Audio embeddings – computed on non‑silent segments using CLAP; stored with segment boundaries.

Fused embeddings – optional: for moments with both speech and visual activity, we compute a joint embedding (concatenation + projection). This enables cross‑modal queries like “tension increases before dialogue”.

6.2 Indexing Strategy

All embeddings are upserted into Qdrant with payload filters for time, video_id, modality, etc.

Payload indexing in Qdrant allows pre‑filtering by video_id or modality before vector search.

For concept‑based queries (e.g., “car”, “confused face”), we also maintain inverted indexes on annotation labels and entities in PostgreSQL (using tsvector). This provides fast exact matches without vector search.

6.3 Query Processing

Query is parsed to extract modality hints and temporal constraints.

For semantic similarity, the query text is embedded with the same model used for the target collection.

Vector search returns top‑k nearest neighbors with payload metadata.

Results are joined with PostgreSQL to fetch full annotation details and compute final intervals.

Temporal operators (BEFORE, AFTER, DURING, OVERLAPS) are applied using SQL range queries.

7. Timestamp‑Accurate Retrieval
   7.1 Query Resolution Pipeline

Step 1 – Parse & Plan: The query engine converts natural language (or structured query) into an execution plan using a rule‑based planner.

Example: “Find exact moment where speaker looks confused” → face_expression=confused AND speaker_id IS NOT NULL → join with face tracks and diarization.

Step 2 – Retrieve Candidates: Fetch all candidate intervals from annotations (via vector or exact search).

Step 3 – Temporal Merge: Overlapping intervals from different sources are merged using a sweep‑line algorithm.

Step 4 – Scoring: Each candidate interval gets a relevance score based on confidence, semantic similarity, and proximity to query intent.

Step 5 – Ranking & Truncation: Return top‑K intervals (default K=10) with start/end times.

7.2 Handling Overlapping / Ambiguous Events

Overlap resolution: When multiple events co‑occur (e.g., a car and a person at same time), we preserve both annotations; the query may specify which to emphasize.

Ambiguity: For fuzzy queries like “tension increases”, we rely on fused embeddings that capture abstract concepts. Training a lightweight classifier on top of CLIP features (trained on movie scripts) can improve this.

Temporal windows: Agents can request “before dialogue” using query modifiers; the engine expands the interval to include preceding context.

7.3 Precision

Timestamps are stored as integer milliseconds.

For word‑level ASR, we have exact start/end per word; for visual events, we snap to the nearest frame boundary.

All returned segments include a preview URL with start time parameter.

8. Agent Interaction Model
   8.1 API Design

Primary interface: RESTful API with JSON over HTTPS.

POST /query – natural language query, returns list of segments.

GET /videos/{id}/segments – list all segments with filters.

GET /videos/{id}/timeline – retrieve all annotations for a time range.

Secondary interface: gRPC for high‑throughput agent interactions (bidirectional streaming).

Authentication: API keys or OAuth2.

8.2 Query Language
We provide a simple structured query language (JSON) for agents that need fine control:

json
{
"query": "car enters frame",
"filters": {
"video_id": ["vid123"],
"time_range": {"start": 0, "end": 600000}
},
"modalities": ["object_detection"],
"temporal_relations": [
{"event": "car", "relation": "BEFORE", "target": "person"}
],
"top_k": 5
}
For natural language, the system uses a small LLM (e.g., Phi-3) as a query parser to convert text to the above structured format. This is separate from the agent’s own LLM.

8.3 Tool Integration

OpenAI Function Calling: VDB exposes tool definitions (retrieve_video_segments) that accept query, video_ids, max_results.

LangChain / LlamaIndex: Plugins that wrap the REST API.

Agent SDKs: Python/TypeScript libraries that abstract the API and provide utility functions (play video, get frames).

9. Scalability & Performance
   9.1 Distributed Processing

Extraction layer: Autoscaling Kubernetes pods based on queue depth. Use GPU nodes for deep learning models.

Orchestration: Apache Airflow for DAGs; each task runs as a KubernetesPodOperator. For very large deployments, switch to Ray for data‑parallel processing.

Storage: PostgreSQL read replicas for metadata; Qdrant cluster with replication factor 3.

9.2 Handling Long Videos & Large Datasets

Chunking: Videos > 10 minutes are split into 5‑minute chunks for parallel feature extraction.

Sharding: Qdrant collections are sharded by video_id % num_shards. Metadata partitioned by month of ingestion.

Caching: Redis cache for frequent queries (e.g., top 100 videos).

Pre‑computed aggregations: Materialized views for commonly accessed objects (e.g., all car appearances).

9.3 Real‑time vs Offline Trade‑offs

Offline (default): Full extraction for all modalities; suitable for archival videos, indexing latency of 1‑2x video length.

Near‑real‑time: For live streams, only lightweight models run (object detection, face) and embeddings are computed on the fly; full indexing performed asynchronously.

Trade‑off: Real‑time sacrifices rich modalities (action recognition, diarization) and uses lower‑resolution models to meet latency SLAs.

10. Future‑Proofing
    10.1 Adding New Modalities

Extractor Registry: A central service registers new extractors (name, input modalities, output schema).

Incremental Processing: When a new extractor is added, the orchestrator replays only the required raw video chunks (or intermediate artifacts) to generate annotations. No need to reprocess entire video from scratch if intermediate results (e.g., frames, audio) are cached.

Metadata Evolution: Annotations table uses JSONB; new fields can be added without schema migration.

10.2 Model Upgrades

Dual‑writing: When a model is upgraded (e.g., Whisper v4), we run both old and new versions for a transition period, storing embeddings with model_version tag.

Gradual Re‑embedding: A background job re‑processes only videos ingested before the upgrade using the new model. Queries can specify min_model_version to guarantee freshness.

Vector index versioning: Qdrant supports multiple named collections; we can create visual_embeddings_v2 and deprecate v1 after migration.

10.3 Backward Compatibility

All query APIs accept an optional model_version parameter.

Old embeddings remain searchable until explicitly migrated; their scores can be down‑weighted if newer versions are available.

The system stores raw features (e.g., detected object bounding boxes, face embeddings) so that future models can recompute embeddings without re‑running heavy detectors.
