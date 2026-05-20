VDB
Video Database — Technical Architecture Plan
Semantic Multimodal Video Storage & Retrieval for Autonomous AI Agents

CLASSIFICATION: ENGINEERING DESIGN DOCUMENT

Version 1.0 | February 2026
Principal Software Architect & AI Systems Engineering

 
SECTION 1 SYSTEM ARCHITECTURE

1. System Architecture
   1.1 Design Philosophy
   VDB is designed as a modality-agnostic, agent-first database. Every architectural decision optimizes for one outcome: an AI agent asking any temporal question about any video should receive precise, confident, sub-second answers. Three core principles govern all decisions:
   • Separation of Concerns: Ingestion, processing, storage, and retrieval are fully decoupled microservices with well-defined contracts.
   • Temporal Supremacy: Every data record in the system is anchored to a time range (start_ms, end_ms). There are no floating facts.
   • Modality Extensibility: New data types are added as new processing workers and embedding namespaces — existing data is never disturbed.

1.2 High-Level Component Map
The system is composed of five logical planes, each independently scalable:

Plane Components Responsibility
Ingestion Plane API Gateway, Media Ingestor, Job Queue Accept media, validate, chunk, dispatch work
Processing Plane Worker Fleet (GPU/CPU), Model Registry, Feature Bus Extract all modalities from raw video
Storage Plane Object Store, Timeseries DB, Vector DB, Graph DB Persist raw media, metadata, embeddings, relationships
Retrieval Plane Query Router, Fusion Engine, Ranker Translate agent queries to time-anchored results
Agent Interface Plane REST API, GraphQL, Tool SDK, MCP Server Expose capabilities to AI agents and developers

1.3 Infrastructure Stack — Concrete Decisions
Component Technology Choice & Rationale
Object Storage S3-compatible (MinIO self-hosted / AWS S3) — raw video, audio, keyframes, transcripts stored as immutable blobs
Message Queue Apache Kafka — durable, replayable, supports fan-out to N parallel processing workers per video
Vector Database Qdrant — native support for named vector spaces per record, payload filtering, and hybrid dense+sparse search
Timeseries/Metadata DB PostgreSQL + TimescaleDB extension — sub-millisecond range queries over temporal event records
Graph Database Neo4j — models speaker co-occurrence, entity relationships, scene transitions as a temporal knowledge graph
Cache Layer Redis — hot query results, embedding lookups, agent session state
Processing Orchestration Temporal.io workflows — durable execution, retry logic, video processing DAGs
Container Orchestration Kubernetes + KEDA — auto-scale GPU worker pools based on queue depth
Model Serving Triton Inference Server — batch inference for embedding models, GPU multiplexing
Observability OpenTelemetry + Grafana/Loki/Tempo — traces from ingest through to retrieval

SECTION 2 INGESTION PIPELINE

2. Ingestion Pipeline
   2.1 Ingestion Entry Points
   VDB accepts video through three ingestion channels:
   • HTTP POST /v1/ingest — multipart upload for files up to 50 GB, resumable via tus protocol
   • URL Ingestion — pass a signed URL (S3, GCS, CDN); the ingestor fetches and stages it directly to object store
   • Streaming Ingest — chunked RTSP/HLS stream support for live video (written to rolling 30-second segments)

2.2 Ingestion Pipeline Stages
On receipt, every video passes through a deterministic 6-stage pipeline before any AI processing begins:

Stage Operations & Outputs

1. Validation MIME type check, codec identification (ffprobe), duration extraction, corruption detection via checksum. Rejects unsupported containers.
2. Normalization Transcode to H.264/AAC MP4 at source resolution (no upscaling). Extract raw PCM audio as WAV. Store both in object store with immutable video_id.
3. Keyframe Extraction ffmpeg scene-change detection (threshold=0.3) + uniform 1fps sampling. Output: JPEG keyframes with frame_index and timestamp_ms metadata stored in TimescaleDB.
4. Job Manifest Creation Generate a processing DAG as a Temporal workflow: one task per processing module. All tasks receive video_id, start_ms, end_ms, and a pointer to the normalized media in object store.
5. Queue Dispatch Publish one Kafka message per task type to topic-partitioned queues (topic: vdb.tasks.{modality}). Enables independent scaling per modality.
6. Status Tracking Create video record in PostgreSQL with status=PROCESSING. Temporal callbacks update status to READY when all tasks complete (or PARTIAL_READY for graceful degradation).

2.3 Chunking Strategy for Long Videos
Videos longer than 10 minutes are processed in overlapping temporal chunks to prevent boundary artifacts:
chunk_duration = 300,000 ms (5 minutes)
chunk_overlap = 10,000 ms (10 seconds each side)
┌──────────────────────────────────────┐
Chunk N : │ 300s core + 10s overlap │
Chunk N+1 : │ 300s core + 10s overlap │
└──────────────────────────────┘
Dedup window at merge: events within 10s boundary are deduplicated by
confidence score and temporal centroid.

SECTION 3 VIDEO DECOMPOSITION STRATEGY

3. Video Decomposition Strategy
   3.1 Decomposition Hierarchy
   Every video is decomposed into a strict four-level temporal hierarchy. Higher levels aggregate lower levels — agents can query at any level:

Level Granularity Detection Method
Frame ~40ms (25fps sampled) Uniform extraction + scene-change keyframes via ffmpeg
Shot 1s – 30s avg PySceneDetect ContentDetector with adaptive threshold
Scene 15s – 5min avg Shot clustering by visual similarity (CLIP embeddings) + transcript topic boundaries
Event Variable, semantic Cross-modal fusion: audio events + visual changes + dialogue topics align to produce named events

3.2 Processing Workers per Modality
Each worker is a stateless containerized service consuming from its Kafka topic. Workers emit results as structured JSON records to a results topic, which are then batch-written to the appropriate store.

3.2.1 Transcript & Speech Worker
• Model: WhisperX (faster-whisper backend) with word-level timestamp alignment via wav2vec2 forced alignment
• Output schema: { word, speaker_id, start_ms, end_ms, confidence } per token
• Sentence-level aggregation with sliding window context for punctuation restoration (Deepmultilingual-punctuation model)
• Language detection per segment — multilingual videos handled natively

3.2.2 Speaker Diarization Worker
• Model: pyannote/speaker-diarization-3.1 — outputs speaker turn boundaries with overlap detection
• Speaker embedding: d-vectors (512-dim) stored per speaker_id using x-vectors from SpeechBrain
• Cross-video speaker identity: optional speaker registry with ANN search against known d-vector database
• Output: { speaker_id, start_ms, end_ms, embedding_id } — merged with transcript by temporal join

3.2.3 Visual Understanding Worker
• Backbone: CLIP ViT-L/14 — frame-level visual embeddings (768-dim) at 1fps + all keyframes
• Object detection: YOLOv8x — { class, confidence, bbox, track_id, frame_ms } for every frame
• Action recognition: VideoMAE-v2 (16-frame sliding window, stride=8 frames) — outputs action labels with temporal span
• Scene classification: Places365 ResNet — indoor/outdoor, environment type per shot
• Optical flow: RAFT model for motion magnitude and direction per frame — used to detect rapid movement or stillness

3.2.4 Face Analysis Worker
• Detection: RetinaFace — sub-pixel bbox at every keyframe
• Recognition: ArcFace (InsightFace) — 512-dim face embedding, stored with track_id for tracking continuity
• Attribute extraction: emotion classification (FER2013 fine-tuned), gaze direction, head pose (6DoF) per face per frame
• Named identity resolution: optional match against registered face gallery; unknown faces get UUID track_id

3.2.5 Audio Event Worker
• Model: PANNs (Pre-trained Audio Neural Networks) — AudioSet-pretrained CNN14 classifier
• Output: { audio_class, confidence, start_ms, end_ms } — 527 AudioSet classes including music, applause, laughter, gunshot, etc.
• Background music detection and beat alignment for music-heavy content

3.2.6 Cross-Modal Fusion Worker
• Runs after all modality workers complete (downstream in Temporal DAG)
• Inputs: transcript segments, speaker turns, detected objects, face emotions, audio events
• Produces fused event records: aligns simultaneous signals into named semantic events with confidence scores
• LLM summarization pass: GPT-4o / Claude 3.5 Sonnet generates a 1-3 sentence natural language description of each scene for dense text indexing

SECTION 4 EMBEDDING & INDEXING

4. Embedding & Indexing
   4.1 Embedding Model Registry
   All embeddings are version-tagged and stored with their model_id. This is the foundation of the future-proofing strategy.

Embedding Type Model Dimensions
Visual Frame CLIP ViT-L/14 768
Visual Scene (temporal) Video-CLIP (S3D backbone) 512
Speech/Audio wav2vec2-large + projected 256
Audio Events PANNs CNN14 feature layer 2048 → 512 (PCA)
Text (transcript) text-embedding-3-large (OpenAI) or E5-large 3072 → 1536
Face Identity ArcFace ResNet100 512
Speaker Voice x-vector (SpeechBrain) 512
Fused Multimodal ImageBind (joint embedding) 1024
Scene Description text-embedding-3-large on LLM-generated summary 1536

4.2 Qdrant Index Structure
Each video is stored as a collection of points in Qdrant. One Qdrant point = one temporal segment. Multiple named vector spaces are attached to each point — Qdrant's multi-vector support is leveraged here natively.

Qdrant Point Schema:
{
id: "uuid-v4",
payload: {
video_id: "vid_abc123",
start_ms: 12400,
end_ms: 15800,
level: "shot", // frame | shot | scene | event
transcript: "He looked at the screen and frowned...",
speakers: ["spk_001", "spk_002"],
objects: ["laptop", "desk", "coffee_mug"],
actions: ["reading", "frowning"],
emotions: { "spk_001": "confused", "spk_001_confidence": 0.82 },
audio_events: ["keyboard_typing"],
scene_desc: "A person sits at a desk, frowning while reading a screen...",
shot_id: "shot_0041",
scene_id: "scene_007",
},
vectors: {
clip_visual: [0.021, -0.334, ... ], // 768-dim
text_semantic: [0.114, 0.072, ... ], // 1536-dim
audio_event: [0.003, -0.021, ... ], // 512-dim
face_emotion: [0.091, 0.441, ... ], // 512-dim
imagebind_fused: [0.022, 0.188, ...], // 1024-dim
}
}

KEY DESIGN Every temporal level (frame, shot, scene, event) has its own points in Qdrant. Queries can specify which level to search, enabling both micro-precise and macro-semantic retrieval.

4.3 TimescaleDB Schema for Temporal Metadata
All structured metadata (not embeddings) is stored in TimescaleDB, partitioned by video_id and time. This enables sub-millisecond temporal range queries without touching the vector index.

CREATE TABLE events (
id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
video_id TEXT NOT NULL,
start_ms BIGINT NOT NULL,
end_ms BIGINT NOT NULL,
level TEXT NOT NULL, -- frame | shot | scene | event
modality TEXT NOT NULL, -- visual | audio | speech | face | fused
label TEXT, -- e.g. 'confused', 'car_entering', 'tension_rising'
confidence FLOAT,
attributes JSONB, -- free-form modality-specific data
embedding_id UUID, -- FK to qdrant point id
model_version TEXT NOT NULL, -- e.g. 'clip-vit-l14-v1'
created_at TIMESTAMPTZ DEFAULT now()
);

SELECT create_hypertable('events', 'start_ms',
partitioning_column => 'video_id',
number_partitions => 8);

CREATE INDEX ON events (video_id, start_ms, end_ms, label);

SECTION 5 TIMESTAMP-ACCURATE RETRIEVAL

5. Timestamp-Accurate Retrieval
   5.1 Query Decomposition Pipeline
   When an agent issues a natural language query, the Query Router decomposes it into a structured retrieval plan before touching any index:

Agent Query: 'Find the exact moment where the speaker looks confused'

Step 1 — Intent Classification (LLM, ~30ms):
primary_modality: face_emotion
secondary_modality: speech
temporal_precision: exact_moment (vs. 'all_instances' | 'longest_segment')
target_entity: speaker (generic) (vs. named person | object)

Step 2 — Query Plan Generation:
Plan A (vector): Search face_emotion vector space for 'confused expression'
Plan B (structured): SELECT from events WHERE label='confused' AND modality='face'
Plan C (hybrid): Re-rank Plan A results using Plan B confidence scores
Strategy: HYBRID (confidence > 0.85 uses structured first, else vector search)

Step 3 — Execution (parallel):

- Qdrant ANN search on face_emotion namespace, top_k=20, filter: video_id IN [scope]
- TimescaleDB structured query for label='confused', confidence >= 0.7

Step 4 — Fusion & Ranking:
Reciprocal Rank Fusion of both result sets
Re-rank by: emotion_confidence _ 0.6 + temporal_isolation_score _ 0.4

Step 5 — Boundary Resolution:
Expand result to shot boundary (extend start_ms/end_ms to containing shot)
Return: { start_ms: 34400, end_ms: 37200, confidence: 0.91, clip_url: ... }

5.2 Vector Search Configuration
The query router selects which vector namespace to search based on query intent:
Query Type Vector Namespace(s) Used
Visual similarity ('find scenes like this image') clip_visual — cosine similarity
Emotion / expression queries face_emotion — cosine + payload filter: modality=face
Sound-based queries ('when does the audience laugh') audio_event — cosine + payload filter: audio_events contains
Natural language / topic queries text_semantic on scene_desc — dense retrieval with BM25 sparse re-rank
Cross-modal queries ('tense music during confrontation') imagebind_fused — single joint search across modalities
Speaker-specific queries speaker_voice + payload filter: speakers contains speaker_id

5.3 Handling Overlapping & Ambiguous Events
A key challenge: multiple events overlap in time (e.g., 'speaker frowns' and 'tense music' both active at t=34.4s). VDB handles this with the following resolution strategy:

• Overlap Graph: TimescaleDB query retrieves all events whose [start_ms, end_ms] overlaps the candidate range. These are returned as a ranked list, not merged.
• Confidence-Weighted Intersection: If the agent query is ambiguous (matches multiple events), the response includes all overlapping events with their individual confidence scores and time spans.
• Specificity Bias: More specific event types rank higher. 'Face shows disgust' outranks 'person present in frame' for an emotion query even if both are valid.
• Temporal Centroid Selection: When the agent asks for 'the exact moment', the temporal centroid of the highest-confidence contiguous event is returned as the primary timestamp.

5.4 Result Schema
RetrievalResult {
query_id: 'qry_abc',
video_id: 'vid_001',
start_ms: 34400,
end_ms: 37200,
duration_ms: 2800,
confidence: 0.91,
evidence: [
{ modality: 'face_emotion', label: 'confused', confidence: 0.89, span: [34400, 37200] },
{ modality: 'speech', label: 'hesitation_detected', confidence: 0.74, span: [35100, 36800] },
{ modality: 'audio_event', label: 'silence', confidence: 0.81, span: [34600, 37000] },
],
clip_url: 's3://vdb-clips/vid_001/34400-37200.mp4',
thumbnail_url: 's3://vdb-thumbs/vid_001/frame_34400.jpg',
context_shot: { shot_id: 'shot_0041', start_ms: 33200, end_ms: 38500 },
overlapping_events: [ ... ],
}

SECTION 6 AGENT INTERACTION MODEL

6. Agent Interaction Model
   6.1 Interface Layers
   VDB exposes three interface layers, each optimized for different agent architectures:

Interface Use Case & Description
REST API Standard HTTP/JSON for simple integrations. Supports all CRUD operations and retrieval queries. Documented via OpenAPI 3.1.
GraphQL API For agents that need to traverse relationships: 'find all scenes where Person A and Person B appear together, then retrieve their dialogue'. Supports temporal graph traversal.
MCP Server (Model Context Protocol) Native Claude/LLM tool integration. Exposes VDB capabilities as MCP tools that agents call directly. Best for multi-step reasoning chains.
Python SDK vdb-sdk pip package — wraps REST API with typed Pydantic models, streaming result support, and helper utilities for timestamp manipulation.
Streaming SSE For long queries or batch processing — server-sent events stream partial results as they become available, enabling agent progress tracking.

6.2 MCP Tool Definitions
The following tools are exposed via the VDB MCP server for direct agent consumption:

Tool: vdb_search
Description: Semantic search over video content. Returns ranked time ranges.
Parameters:
query: string — Natural language query
video_ids: string[] — Scope to specific videos (optional, default: all)
modalities: string[] — ['visual','speech','face','audio'] (default: all)
level: enum — 'frame'|'shot'|'scene'|'event' (default: 'shot')
top_k: int — max results (default: 5)
min_confidence: float — filter threshold (default: 0.6)

Tool: vdb_get_context
Description: Get surrounding context for a known timestamp.
Parameters:
video_id: string
timestamp_ms: int
context_window_ms: int — expand ± N ms (default: 30000)

Tool: vdb_query_structured
Description: SQL-like structured query over event metadata.
Parameters:
video_id: string
filter: object — { modality, label, confidence_gte, start_ms_gte, end_ms_lte }
sort_by: string — 'confidence'|'start_ms'|'duration'

Tool: vdb_list_speakers
Description: List all detected speakers with their total speaking time.
Parameters: { video_id: string }

Tool: vdb_get_transcript
Description: Retrieve word-level transcript for a time range.
Parameters: { video_id: string, start_ms: int, end_ms: int }

Tool: vdb_clip_url
Description: Get a signed URL for a specific video clip.
Parameters: { video_id: string, start_ms: int, end_ms: int, format: 'mp4'|'webm' }

6.3 Query Language (VDB-QL)
For power users and programmatic agent use, VDB-QL is a domain-specific query language that enables complex temporal and cross-modal queries not expressible in simple NL:
-- Find all moments where a car enters AND speaker expresses surprise, within 5 seconds
FIND MOMENTS WHERE
VISUAL CONTAINS object='car' WITH enter_frame=true
AND WITHIN 5000ms
SPEECH EMOTION = 'surprise' WITH confidence >= 0.75
IN VIDEO 'vid_001'
RETURN start_ms, end_ms, confidence, evidence
ORDER BY confidence DESC;

-- Find all scenes where tension increases before spoken dialogue
FIND SCENES WHERE
AUDIO energy_trend = 'increasing' DURATION > 3000ms
FOLLOWED_BY WITHIN 2000ms
SPEECH duration > 1000ms
RETURN scene_id, start_ms, end_ms;

SECTION 7 SCALABILITY & PERFORMANCE

7. Scalability & Performance
   7.1 Processing Throughput Targets
   Scenario Target Mechanism
   Single 1-hour video, all modalities < 8 minutes wall-clock 12x parallelism via Kafka partitioning + GPU worker pool
   100 concurrent video ingests Linear scale with worker count KEDA auto-scales GPU pods based on Kafka consumer lag
   Query latency (single video, hot) < 150ms p99 Redis cache for top-k results; Qdrant in-memory HNSW index
   Query latency (cross-library, cold) < 800ms p99 Distributed Qdrant with pre-filtered payload search
   Transcript word lookup by timestamp < 5ms TimescaleDB B-tree index on (video_id, start_ms)

7.2 Handling Long Videos (Feature Films, Lectures, Sports)
• Chunk processing (Section 2.3) ensures no single task exceeds 5 minutes of content, capping GPU memory requirements per worker regardless of total video length.
• Qdrant payload filtering pre-filters by video_id before vector search, preventing cross-video contamination and improving query speed proportional to library size.
• Scene-level summaries enable fast coarse retrieval for long videos — agent first searches scenes (N=50–200 points), then drills into shots only within the matching scene.
• Video manifests in TimescaleDB allow agents to get a high-level temporal map of any video in < 10ms, supporting hierarchical retrieval strategies.

7.3 Real-Time vs. Offline Processing Trade-offs
Capability Approach
Transcript (speech-to-text) Near real-time: WhisperX processes 30s chunks with 3-5s latency. Available within ~30s of ingest completion.
Object detection + visual embeddings Offline: processes full video post-ingest. Batched inference at 4x video speed on A10 GPU.
Face recognition (with gallery) Offline: requires full video pass for consistent track_id assignment. Available ~1min after ingest for 30min video.
LLM-generated scene descriptions Deferred: lowest priority, runs after all other modalities complete. Significantly improves NL query quality.
Streaming live video Rolling 30s segments processed in parallel. Query API returns LIVE_PARTIAL status; available timestamps grow in real-time.

7.4 Caching Strategy
• Query result cache (Redis TTL=10min): identical queries within a session return cached results instantly.
• Embedding cache (Redis LRU, 8GB): frequently accessed frame embeddings cached to avoid Qdrant round-trips.
• Clip URL cache: signed S3 URLs pre-generated for top retrieval results and cached for 1 hour.
• HNSW index pre-warming: on Qdrant startup, top-100 most-queried video collections are loaded into memory.

SECTION 8 FUTURE-PROOFING

8. Future-Proofing
   8.1 Model Version Management
   Every embedding stored in Qdrant carries a model_version tag in its payload. When a model is upgraded:
1. New model is registered in the Model Registry with a new model_id (e.g., clip-vit-l14-v2).
1. A background migration job reads all points with the old model_id and re-embeds them in batches.
1. New embeddings are written to a new named vector namespace (e.g., clip_visual_v2) while the old namespace remains live.
1. A feature flag controls which namespace the Query Router uses — enables A/B testing before full cutover.
1. Old namespace is dropped only after the cutover flag is set to 100% and old embeddings are confirmed deleted.

CRITICAL Because video_ids and temporal metadata never change, model upgrades only require re-embedding — no re-ingestion, no re-processing of raw media, no downtime.

8.2 Adding New Modalities
The worker architecture is designed for zero-disruption modality addition:
• Create a new worker image that consumes from vdb.tasks.{new_modality} Kafka topic
• Define a new embedding namespace in Qdrant (add to the point schema going forward)
• Backfill: a replay job publishes historical video_ids to the new modality's Kafka topic
• Existing points receive the new vector namespace added via Qdrant's upsert operation (partial update)
• Register new modality in the Query Router's intent classifier fine-tuning dataset and retrain (weekly job)

8.3 Planned Modality Roadmap
Modality Implementation Approach Priority
Lip reading / visual speech AV-HuBERT model — cross-validate with audio transcript for noisy environments High
Sign language detection MediaPipe Holistic + temporal GNN for sign sequence classification Medium
Text on screen (OCR) PaddleOCR on keyframes — adds text_ocr vector namespace and structured label High
Depth / 3D scene estimation Depth Anything v2 — enables spatial queries like 'foreground vs. background events' Medium
Thermal / IR video Separate ingestion path; same processing pipeline with modality-specific workers Low
Multi-camera scene linking Graph edges in Neo4j linking time-synchronized frames across camera streams Medium

8.4 Schema Evolution
The events table in TimescaleDB uses a JSONB attributes column for all modality-specific fields. This prevents schema migrations for new features — new fields are simply written to attributes without altering the table structure. Qdrant's payload is similarly schema-free JSON.
Hard schema contracts (video_id, start_ms, end_ms, level, modality) are intentionally minimal and stable — these are the temporal anchors that will never change. All modality-specific richness lives in the flexible attributes layer.

SECTION 9 SECURITY & DATA GOVERNANCE

9. Security & Data Governance
   9.1 Access Control
   • All APIs require JWT Bearer tokens with scope-based permissions: vdb:read, vdb:write, vdb:admin
   • Video-level ACLs stored in PostgreSQL: per-video permission matrix supporting viewer, editor, and owner roles
   • Qdrant payload filters automatically inject video_id whitelist based on caller's ACL at query time — agents cannot access videos they lack permission for
   • All S3 clip URLs are pre-signed with 1-hour expiry — no public buckets

9.2 PII & Face Data Handling
Face recognition data is treated as biometric PII. Separate storage namespace with explicit opt-in per video. Face embeddings are stored encrypted at rest (AES-256). GDPR right-to-erasure is implemented via cascade delete from face_gallery → face_events → Qdrant points.
9.3 Audit Logging
Every API call (read and write) is logged to an append-only audit table with caller_id, video_id, query, timestamp, and result_count. OpenTelemetry traces connect API calls through the full processing chain for compliance and debugging.

SECTION A APPENDIX — SYSTEM COMPONENT MAP

Appendix A: Component Map Summary
┌─────────────────────────────────────────────────────────────┐
│ AI AGENT / CLIENT │
│ REST API │ GraphQL │ MCP Tools │ Python SDK │
└──────────────────────────┬──────────────────────────────────┘
│
┌───────────▼───────────┐
│ QUERY ROUTER │ Redis Cache
│ Intent Classifier │◄────────────
│ Plan Generator │
└──────┬──────────┬──────┘
│ │
┌───────────▼─┐ ┌───▼────────────┐
│ Qdrant │ │ TimescaleDB │
│ (Vectors) │ │ (Metadata) │
└─────────────┘ └────────────────┘
│ │
┌──────▼──────────▼──────┐
│ Fusion & Ranker │
│ RRF + Re-rank Engine │
└──────────┬─────────────┘
│
┌──────────▼─────────────┐
│ RetrievalResult + │
│ Signed S3 Clip URL │
└────────────────────────┘

INGESTION PLANE:
HTTP/URL/Stream ──► Kafka ──► Worker Fleet (GPU Pods on K8s)
Workers: Whisper | Diarization | CLIP | YOLO | ArcFace | PANNs
Results ──► TimescaleDB + Qdrant + Neo4j + Object Store (S3)

SUMMARY VDB is a purpose-built temporal knowledge base for video. Every design decision — from Kafka fan-out to Qdrant multi-vector namespaces to TimescaleDB hypertables — serves a single objective: any AI agent should be able to ask any question about any video and receive a precise, evidence-backed timestamp in under one second.
