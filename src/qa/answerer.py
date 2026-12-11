"""Evidence sentence extraction (100% offline) and optional LLM-based Q&A synthesis."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import requests

from src.retrieval.bm25 import tokenize
from src.retrieval.dense import DenseRetriever


SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(])")


def split_sentences(text: str, min_chars: int = 25) -> List[str]:
    raw = SENT_SPLIT_RE.split(text.strip())
    return [s.strip() for s in raw if len(s.strip()) >= min_chars]


def highlight_keywords(text: str, query: str) -> str:
    """Wrap matched query tokens in markdown bold/highlight tags."""
    q_tokens = sorted(set(tokenize(query, remove_stopwords=True)), key=len, reverse=True)
    if not q_tokens:
        return text
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in q_tokens if len(t) >= 3) + r")\b",
        flags=re.IGNORECASE,
    )
    if not pattern.pattern or pattern.pattern == r"\b()\b":
        return text
    return pattern.sub(r"**`\1`**", text)


def extract_evidence_sentences(
    query: str,
    retrieved_docs: List[Dict],
    dense_retriever: Optional[DenseRetriever] = None,
    top_k_sentences: int = 3,
    min_chars: int = 25,
) -> List[Dict]:
    """Extract the most relevant evidence sentences from top retrieved abstracts.

    Works 100% offline. Uses dense cosine similarity when a DenseRetriever is available
    (supporting both English and Vietnamese queries), falling back to lexical overlap.
    """
    candidates: List[Dict] = []
    for doc in retrieved_docs[:5]:
        sents = doc.get("sentences") or split_sentences(doc.get("text", ""), min_chars=min_chars)
        for s in sents:
            if len(s.strip()) < min_chars:
                continue
            candidates.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "sentence": s.strip(),
                    "doc_rank": doc["rank"],
                }
            )
    if not candidates:
        return []

    if dense_retriever is not None:
        q_emb = dense_retriever.encode_queries([query], show_progress=False)
        sent_texts = [
            f"{dense_retriever.doc_prefix}{c['title']}: {c['sentence']}"
            if c.get("title")
            else f"{dense_retriever.doc_prefix}{c['sentence']}"
            for c in candidates
        ]
        s_embs = dense_retriever.encode_texts(sent_texts, show_progress=False)
        sims = (s_embs @ q_emb.T).reshape(-1)
        for c, sc in zip(candidates, sims):
            c["score"] = float(sc)
    else:
        q_toks = set(tokenize(query))
        for c in candidates:
            s_toks = set(tokenize(c["sentence"]))
            overlap = len(q_toks & s_toks) / max(1, len(q_toks))
            c["score"] = float(overlap)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k_sentences]


def build_extractive_answer(
    query: str,
    evidence_sentences: List[Dict],
    language: str = "vi",
) -> str:
    """Format an offline grounded answer directly from top extracted evidence sentences."""
    if not evidence_sentences:
        return (
            "Không tìm thấy câu bằng chứng phù hợp trong các tài liệu truy xuất."
            if language == "vi"
            else "No matching evidence sentences found in the retrieved abstracts."
        )

    header = (
        f"**Tóm tắt bằng chứng khoa học liên quan nhất cho truy vấn:** *\"{query}\"*\n\n"
        if language == "vi"
        else f"**Top scientific evidence extracted for:** *\"{query}\"*\n\n"
    )
    bullets = []
    for idx, ev in enumerate(evidence_sentences, start=1):
        bullets.append(
            f"{idx}. \"{ev['sentence']}\"  \n"
            f"   — *Nguồn: Doc `{ev['doc_id']}` (Rank #{ev['doc_rank']}) — {ev['title']}* "
            f"(độ tương đồng câu: `{ev['score']:.3f}`)"
        )
    return header + "\n\n".join(bullets)


def generate_llm_answer(
    query: str,
    retrieved_docs: List[Dict],
    api_key: str,
    provider: str = "gemini",
    model_name: str = "gemini-2.0-flash",
    language: str = "vi",
) -> str:
    """Optional generative RAG synthesis using Gemini or OpenAI-compatible API."""
    context_blocks = []
    for d in retrieved_docs[:5]:
        context_blocks.append(
            f"[Doc {d['doc_id']}] Title: {d['title']}\nAbstract: {d['text']}"
        )
    context_str = "\n\n".join(context_blocks)
    lang_instr = (
        "Trả lời ngắn gọn, chính xác bằng tiếng Việt."
        if language == "vi"
        else "Answer concisely and accurately in English."
    )
    prompt = (
        "You are a scientific fact-checking and QA assistant. "
        "Based ONLY on the provided scientific abstracts, answer or assess the user's claim/question. "
        "Cite supporting or refuting abstracts using [Doc <id>] notation. "
        "If the abstracts do not contain enough evidence, state so clearly. "
        f"{lang_instr}\n\n"
        f"Query / Claim: {query}\n\n"
        f"Retrieved Scientific Abstracts:\n{context_str}"
    )

    if provider == "gemini":
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    elif provider == "openai":
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
