"""Answer generation. Two providers:
- ExtractiveGenerator (default, offline): builds the answer from the most relevant evidence sentences.
- LLMGenerator (optional): any OpenAI-compatible chat endpoint, configured with LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
Both return the same Draft, so the verifier treats them identically.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import httpx

from app.config import get_settings
from app.generation.claim_extractor import is_factual, split_sentences
from app.generation.prompts import SYSTEM_PROMPT, build_user_message
from app.retrieval.evidence_selector import Evidence
from app.retrieval.text import content_set
from app.security.prompt_injection import scan_for_instructions

log = logging.getLogger("generation")


class GenerationError(Exception):
    pass


@dataclass
class DraftClaim:
    text: str
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class Draft:
    answer_text: str
    claims: list[DraftClaim]
    model_name: str


class ExtractiveGenerator:
    """Greedy evidence selection: each chosen sentence must cover a question term that earlier
    sentences did not, so multi-document questions get one sentence per missing fact."""

    name = "extractive-v1"
    max_sentences = 4

    def generate(self, question: str, evidence: list[Evidence]) -> Draft:
        q_terms = content_set(question)
        candidates: list[tuple[str, str, set[str], float]] = []  # (sentence, evidence_id, terms, passage score)
        for ev in evidence:
            for sentence in split_sentences(ev.chunk["text"]):
                if not is_factual(sentence) or scan_for_instructions(sentence):
                    continue  # instruction-like document text is never used as an answer
                terms = content_set(sentence)
                if q_terms & terms:
                    candidates.append((sentence, ev.evidence_id, terms, ev.score))

        uncovered = set(q_terms)
        chosen: list[DraftClaim] = []
        chosen_terms: list[set[str]] = []
        while uncovered and len(chosen) < self.max_sentences and candidates:
            best = max(candidates, key=lambda c: (len(c[2] & uncovered), c[3]))
            gain = best[2] & uncovered
            if not gain:
                break
            candidates.remove(best)
            if any(len(best[2] & prev) / max(1, len(best[2] | prev)) > 0.7 for prev in chosen_terms):
                continue  # near-duplicate of a sentence already chosen
            chosen.append(DraftClaim(best[0], [best[1]]))
            chosen_terms.append(best[2])
            uncovered -= gain
        if not chosen:
            return Draft("", [], self.name)
        return Draft(" ".join(c.text for c in chosen), chosen, self.name)


class LLMGenerator:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = f"llm:{model}"

    def generate(self, question: str, evidence: list[Evidence]) -> Draft:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(question, [
                    {**e.chunk, "evidence_id": e.evidence_id} for e in evidence])},
            ],
        }
        try:
            resp = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.api_key}"})
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(_strip_fences(content))
        except Exception as exc:  # network, HTTP, or JSON problem
            raise GenerationError(f"LLM call failed: {type(exc).__name__}") from exc
        return parse_llm_output(data, {e.evidence_id for e in evidence}, self.name)


def parse_llm_output(data: dict, valid_ids: set[str], model_name: str) -> Draft:
    if not isinstance(data, dict) or not isinstance(data.get("claims", []), list):
        raise GenerationError("LLM output does not match the required schema")
    claims: list[DraftClaim] = []
    for item in data.get("claims", []):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise GenerationError("Malformed claim in LLM output")
        ids = [i for i in item.get("evidence_ids", []) if isinstance(i, str)]
        # Drop IDs the model invented. Claims left without any valid ID are kept but will be
        # verified as NOT_ENOUGH_EVIDENCE rather than silently attached to a source.
        claims.append(DraftClaim(item["text"].strip(), [i for i in ids if i in valid_ids]))
    answer = data.get("answer") if isinstance(data.get("answer"), str) else " ".join(c.text for c in claims)
    return Draft(answer.strip(), claims, model_name)


def _strip_fences(content: str) -> str:
    content = content.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.S)
    return m.group(1) if m else content




def get_generator(prefer_llm: bool = True):
    settings = get_settings()
    if prefer_llm and settings.llm_base_url and settings.llm_api_key and settings.llm_model:
        return LLMGenerator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    return ExtractiveGenerator()
