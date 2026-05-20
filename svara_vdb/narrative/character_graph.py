"""
svara_vdb/narrative/character_graph.py

Character knowledge graph for a movie.
Built during ingest, queried during retrieval to enrich scene scoring.

Storage: movies/{movie_id}/character_graph.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

from svara_vdb.config import CharacterGraphModel, CharacterModel, RelationshipModel


class CharacterGraph:
    """
    In-memory representation of a movie's character graph.
    Loaded from character_graph.json at query time.
    """

    def __init__(self, movie_id: str):
        self.movie_id     = movie_id
        self.characters:  Dict[str, CharacterModel]   = {}
        self.relationships: List[RelationshipModel]   = []

    @classmethod
    def load(cls, movie_dir: str, movie_id: str) -> "CharacterGraph":
        g = cls(movie_id)
        path = Path(movie_dir) / "character_graph.json"
        if not path.exists():
            return g
        data = CharacterGraphModel.model_validate_json(path.read_text())
        for char in data.characters:
            g.characters[char.name.lower()] = char
        g.relationships = data.relationships
        return g

    def save(self, movie_dir: str):
        model = CharacterGraphModel(
            movie_id      = self.movie_id,
            characters    = list(self.characters.values()),
            relationships = self.relationships,
        )
        path = Path(movie_dir) / "character_graph.json"
        path.write_text(model.model_dump_json(indent=2))
        print(f"  CharacterGraph: saved {len(self.characters)} chars, "
              f"{len(self.relationships)} relations → {path}")

    # ──────────────────────────────────────────────────────────────────────
    # Building the graph
    # ──────────────────────────────────────────────────────────────────────

    def add_character(self, name: str, narrative_role: str = "unknown"):
        key = name.lower()
        if key not in self.characters:
            self.characters[key] = CharacterModel(
                name=name, narrative_role=narrative_role
            )

    def set_face_embedding(self, name: str, embedding: List[float]):
        key = name.lower()
        if key in self.characters:
            self.characters[key].face_embedding = embedding

    def add_appearance(self, name: str, start_ms: int, end_ms: int):
        key = name.lower()
        if key in self.characters:
            self.characters[key].appears_at.append([start_ms, end_ms])

    def add_relationship(self, from_char: str, to_char: str,
                         rel_type: str, sentiment: str,
                         intensity: float = 0.5,
                         key_frames: Optional[List[int]] = None):
        self.relationships.append(RelationshipModel(
            from_character = from_char,
            to_character   = to_char,
            type           = rel_type,
            sentiment      = sentiment,
            intensity      = intensity,
            key_frames     = key_frames or [],
        ))

    # ──────────────────────────────────────────────────────────────────────
    # Querying the graph
    # ──────────────────────────────────────────────────────────────────────

    def get_characters_at_frame(self, frame_num: int, fps: float) -> List[str]:
        """Return names of characters appearing at a given frame."""
        ms = int(frame_num / fps * 1000)
        present = []
        for name, char in self.characters.items():
            for (s, e) in char.appears_at:
                if s <= ms <= e:
                    present.append(char.name)
                    break
        return present

    def get_relationship(self, char_a: str, char_b: str
                         ) -> Optional[RelationshipModel]:
        """Return relationship between two characters (bidirectional lookup)."""
        a, b = char_a.lower(), char_b.lower()
        for rel in self.relationships:
            fa = rel.from_character.lower()
            ta = rel.to_character.lower()
            if (fa == a and ta == b) or (fa == b and ta == a):
                return rel
        return None

    def intensity_at_frame(self, frame_num: int) -> float:
        """
        Returns peak relationship intensity for any relationship
        whose key_frames include this frame.
        Used to boost scene scores during retrieval.
        """
        if not self.relationships:
            return 0.0
        max_intensity = 0.0
        for rel in self.relationships:
            if frame_num in rel.key_frames:
                max_intensity = max(max_intensity, rel.intensity)
        return max_intensity

    def build_from_transcript(self, transcript: List[Dict],
                               fps: float = 24.0):
        """
        Build basic character graph from transcript segments.
        Names come from labeled SRT speakers.
        Relations extracted by simple co-occurrence heuristics
        (Phi-3 extraction is handled separately in relation_extractor.py).
        """
        # Register characters from transcript
        speaker_counts: Dict[str, int] = {}
        for seg in transcript:
            speaker = seg.get("speaker", "unknown")
            if speaker and speaker != "unknown":
                speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1
                self.add_character(speaker)
                ms = seg.get("start_ms", 0)
                end_ms = seg.get("end_ms", 0)
                self.add_appearance(speaker, ms, end_ms)

        print(f"  CharacterGraph: found {len(self.characters)} unique speakers")

    def __repr__(self) -> str:
        return (f"CharacterGraph({self.movie_id!r}, "
                f"chars={len(self.characters)}, rels={len(self.relationships)})")
