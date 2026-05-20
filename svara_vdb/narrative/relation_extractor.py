# RESPONSIBILITY: extracts character relationships from dialogue using a local LLM
# INPUTS: transcript segments with resolved speaker names
# OUTPUTS: list of relationship dicts written into the character graph

from __future__ import annotations

import json
import re
from typing import List, Dict, Optional


# ── Constants ──────────────────────────────────────────────────────────────
BLOCK_SIZE          = 20    # dialogue lines per extraction batch
MAX_NEW_TOKENS      = 512
RELATION_TYPES = [
    "romantic_partner", "romantic_volatile", "controlling_mentor",
    "adversarial", "familial", "ally", "subordinate", "estranged",
    "obsessive", "protective", "unknown",
]
SENTIMENT_TYPES = [
    "warm", "tense_dominant", "charged_unstable", "hostile",
    "cold", "fearful", "affectionate", "neutral",
]


# ── Prompt template ────────────────────────────────────────────────────────
_RELATION_PROMPT = """You are analysing dialogue from a film to extract character relationships.

Given the following dialogue excerpt, identify relationships between characters.
For each relationship found, output ONLY valid JSON — no prose, no markdown.

Format (one per line):
{{"from": "Character A", "to": "Character B", "type": "<relation_type>", "sentiment": "<sentiment>", "intensity": <0.0-1.0>}}

Relation types: {relation_types}
Sentiment types: {sentiment_types}

Dialogue:
{dialogue}

JSON relationships (one per line, nothing else):"""


def _build_prompt(dialogue_block: List[Dict]) -> str:
    """Format a block of dialogue segments into a prompt string."""
    lines = []
    for seg in dialogue_block:
        speaker   = seg.get("speaker", "unknown")
        addressee = seg.get("addressee", "")
        text      = seg.get("text", "")
        if addressee and addressee != "unknown":
            lines.append(f"{speaker} (to {addressee}): {text}")
        else:
            lines.append(f"{speaker}: {text}")

    return _RELATION_PROMPT.format(
        relation_types=", ".join(RELATION_TYPES),
        sentiment_types=", ".join(SENTIMENT_TYPES),
        dialogue="\n".join(lines),
    )


def _parse_llm_output(raw_output: str) -> List[Dict]:
    """
    Parse LLM response into a list of relationship dicts.
    Handles partial output and malformed JSON lines gracefully.
    """
    relationships = []
    for line in raw_output.strip().split("\n"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if all(k in obj for k in ("from", "to", "type", "sentiment")):
                obj["intensity"] = float(obj.get("intensity", 0.5))
                obj["intensity"] = max(0.0, min(1.0, obj["intensity"]))
                relationships.append(obj)
        except (json.JSONDecodeError, ValueError):
            continue
    return relationships


def _extract_with_rules(transcript_segments: List[Dict]) -> List[Dict]:
    """
    Rule-based fallback relationship extraction (no LLM needed).
    Identifies pairs of speakers who talk to each other frequently.
    Used when Phi-3 is not available.
    """
    from collections import defaultdict

    pair_counts: Dict = defaultdict(int)

    for seg in transcript_segments:
        speaker   = seg.get("speaker", "unknown")
        addressee = seg.get("addressee", "unknown")
        if speaker == "unknown" or addressee == "unknown":
            continue
        key = tuple(sorted([speaker, addressee]))
        pair_counts[key] += 1

    relationships = []
    for (char_a, char_b), count in pair_counts.items():
        intensity = min(1.0, count / 20.0)   # normalise, cap at 1.0
        if intensity > 0.1:
            relationships.append({
                "from":      char_a,
                "to":        char_b,
                "type":      "unknown",
                "sentiment": "neutral",
                "intensity": round(intensity, 3),
            })

    return relationships


class RelationExtractor:
    """
    Extracts character relationships from transcript dialogue.

    Primary:  Phi-3-mini (4-bit quantised) via transformers — local, offline
    Fallback: Rule-based co-occurrence counting (no model needed)

    Output is written directly into the CharacterGraph via add_relationship().
    """

    def __init__(self, device: str = "cpu", use_llm: bool = True):
        self.device  = device
        self.use_llm = use_llm
        self._model     = None
        self._tokenizer = None

    def _load_phi3(self) -> bool:
        """Lazy-load Phi-3-mini with 4-bit quantisation."""
        if self._model is not None:
            return True
        if not self.use_llm:
            return False
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            import torch

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model_id = "microsoft/Phi-3-mini-4k-instruct"
            print(f"  [RelationExtractor] Loading {model_id} (4-bit)...")

            self._tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quant_config,
                device_map=self.device,
                trust_remote_code=True,
            )
            print(f"  [RelationExtractor] Phi-3 loaded")
            return True

        except ImportError as error:
            print(f"  [RelationExtractor] Missing dependency: {error}")
            print("                      pip install transformers bitsandbytes")
            return False
        except Exception as error:
            print(f"  [RelationExtractor] Phi-3 load failed: {error}")
            print("  [RelationExtractor] Falling back to rule-based extraction")
            return False

    def _run_phi3(self, prompt: str) -> str:
        """Run Phi-3 inference on a single prompt. Returns raw text output."""
        import torch
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        # Decode only the new tokens (not the prompt)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def run(
        self,
        transcript_segments: List[Dict],
        character_graph,     # svara_vdb.narrative.character_graph.CharacterGraph
    ) -> None:
        """
        Extract relationships from transcript and write them into character_graph.
        transcript_segments: [{speaker, text, start_ms, end_ms, ...}]
        character_graph: CharacterGraph instance (modified in-place)
        """
        # Filter to segments with known speakers only
        known_segs = [
            s for s in transcript_segments
            if s.get("speaker", "unknown") not in ("unknown", "")
            and not s["speaker"].startswith("SPEAKER_")
        ]

        if len(known_segs) < 2:
            print("  [RelationExtractor] Not enough named dialogue — using rule-based fallback")
            relationships = _extract_with_rules(transcript_segments)
        elif self._load_phi3():
            relationships = self._run_llm_extraction(known_segs)
        else:
            print("  [RelationExtractor] Using rule-based extraction")
            relationships = _extract_with_rules(known_segs)

        # Deduplicate and write into graph
        seen_pairs = set()
        added = 0
        for rel in relationships:
            pair = tuple(sorted([rel["from"], rel["to"]]))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            character_graph.add_relationship(
                from_char  = rel["from"],
                to_char    = rel["to"],
                rel_type   = rel.get("type", "unknown"),
                sentiment  = rel.get("sentiment", "neutral"),
                intensity  = rel.get("intensity", 0.5),
            )
            added += 1

        print(f"  [RelationExtractor] Added {added} relationships to graph")

    def _run_llm_extraction(self, segments: List[Dict]) -> List[Dict]:
        """
        Run Phi-3 on dialogue in blocks of BLOCK_SIZE segments.
        Aggregates results across all blocks.
        """
        all_relationships = []
        total = len(segments)

        for block_start in range(0, total, BLOCK_SIZE):
            block = segments[block_start:block_start + BLOCK_SIZE]
            prompt = _build_prompt(block)
            try:
                raw = self._run_phi3(prompt)
                rels = _parse_llm_output(raw)
                all_relationships.extend(rels)
                print(f"  [RelationExtractor] Block {block_start//BLOCK_SIZE + 1}: "
                      f"{len(rels)} relationships found")
            except Exception as error:
                print(f"  [RelationExtractor] Block failed: {error} — skipping")

        return all_relationships

    def unload(self):
        """Free GPU memory used by Phi-3."""
        if self._model is not None:
            import torch
            del self._model
            del self._tokenizer
            self._model     = None
            self._tokenizer = None
            torch.cuda.empty_cache()
            print("  [RelationExtractor] Phi-3 unloaded")
