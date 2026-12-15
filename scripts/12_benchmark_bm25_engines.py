"""Step 12: Side-by-side BM25 Engine & Analyzer Benchmark on allenai/scifact (Dev, 300 claims).

Compares the project's custom FastBM25Retriever against embedded Python alternatives
that replicate Elasticsearch/Lucene BM25 without running a separate ES server:
  1. FastBM25Retriever (default)                — current baseline (k1=1.5, b=0.75)
  2. FastBM25Retriever (+ Greek norm)           — current biomedical Greek normalization
  3. FastBM25Retriever (+ Enhanced Bio Analyzer)— Greek + asciifolding + hyphen/CamelCase/alnum split
  4. bm25s (Lucene BM25 + Snowball Stemmer)     — Elasticsearch/Lucene BM25 formula + PyStemmer
  5. bm25s (Lucene BM25 + Enhanced Bio Tokens)  — Lucene BM25 + custom biomedical tokenizer
  6. Tantivy (Rust Lucene, en_stem)             — embedded mini-Elasticsearch (title + abstract)
  7. Tantivy (en_stem + Greek + title boost 2x) — embedded mini-Elasticsearch with field boosting

Install optional libraries on Colab/Local before running:
  pip install -q bm25s PyStemmer tantivy
  python scripts/12_benchmark_bm25_engines.py
"""

from __future__ import annotations

import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import download_scifact, format_document, load_scifact_split
from src.evaluation.metrics import evaluate_run, paired_significance_test
from src.retrieval.bm25 import (
    ENGLISH_STOPWORDS,
    GREEK_TO_ASCII,
    FastBM25Retriever,
)

# Regex patterns for enhanced biomedical tokenization (ES word_delimiter_graph style)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-+][a-z0-9]+)*")
_CAMEL_OR_ALNUM_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|[0-9]+")
_TANTIVY_SPECIAL_RE = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def normalize_greek_and_ascii(text: str) -> str:
    """Apply Greek-to-ASCII mapping + Unicode ASCII folding (e.g. naïve -> naive, IFN-γ -> IFN-gamma)."""
    if not text:
        return ""
    out = text
    for ch, name in GREEK_TO_ASCII.items():
        if ch in out:
            out = out.replace(ch, name)
        upper_ch = ch.upper()
        if upper_ch in out:
            out = out.replace(upper_ch, name)
    # NFKD + strip combining marks (equivalent to Lucene/ES asciifolding)
    out = unicodedata.normalize("NFKD", out)
    out = "".join(c for c in out if not unicodedata.combining(c))
    return out


def tokenize_bio_enhanced(
    text: str,
    remove_stopwords: bool = True,
    stemmer=None,
) -> List[str]:
    """Biomedical analyzer inspired by Elasticsearch Custom Analyzer:
    - Greek symbol normalization (α->alpha, γ->gamma)
    - ASCII folding (naïve->naive, Sjögren->Sjogren)
    - Preserve original compound tokens (IL-6, CD4+, hTRPML1)
    - Emit hyphen-split AND CamelCase/alpha-numeric sub-tokens (hTRPML1 -> h, trpml, 1; IL6 -> il, 6)
    - Optional lightweight stemming while keeping negation words (no, not, without)
    """
    norm_text = normalize_greek_and_ascii(text)
    tokens: List[str] = []

    # First capture raw whitespace/punctuation chunks preserving case for CamelCase splitting
    for chunk in re.findall(r"[A-Za-z0-9]+(?:[-+][A-Za-z0-9]+)*", norm_text):
        low = chunk.lower()
        if remove_stopwords and low in ENGLISH_STOPWORDS:
            continue

        emitted = [low]
        # Hyphen sub-tokens (e.g. il-6 -> il, 6)
        if "-" in low:
            for part in low.split("-"):
                if part and (not remove_stopwords or part not in ENGLISH_STOPWORDS):
                    emitted.append(part)

        # CamelCase / letter-digit boundary sub-tokens (e.g. hTRPML1 -> trpml, 1; IL6 -> il, 6)
        subparts = [p.lower() for p in _CAMEL_OR_ALNUM_RE.findall(chunk)]
        if len(subparts) > 1:
            for sp in subparts:
                if len(sp) >= 2 and (not remove_stopwords or sp not in ENGLISH_STOPWORDS):
                    emitted.append(sp)

        # Deduplicate per chunk while preserving order
        seen = set()
        for tok in emitted:
            if tok not in seen:
                seen.add(tok)
                tokens.append(tok)
                if stemmer is not None and len(tok) > 3 and tok.isalpha():
                    st = stemmer.stemWord(tok)
                    if st and st != tok and st not in seen:
                        seen.add(st)
                        tokens.append(st)
    return tokens


class EnhancedFastBM25(FastBM25Retriever):
    """FastBM25Retriever using tokenize_bio_enhanced (no external server required)."""

    def __init__(self, stemmer=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.stemmer = stemmer

    def build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        import numpy as np
        from collections import Counter
        from scipy import sparse

        self.doc_ids = list(corpus.keys())
        n_docs = len(self.doc_ids)
        vocab: Dict[str, int] = {}
        rows, cols, tfs = [], [], []
        doc_lens = np.empty(n_docs, dtype=np.float32)

        for d_idx, did in enumerate(self.doc_ids):
            text = format_document(
                corpus[did], use_title=self.use_title, title_boost=self.title_boost
            )
            toks = tokenize_bio_enhanced(
                text, remove_stopwords=self.remove_stopwords, stemmer=self.stemmer
            )
            doc_lens[d_idx] = float(len(toks))
            for term, tf in Counter(toks).items():
                t_idx = vocab.get(term)
                if t_idx is None:
                    t_idx = len(vocab)
                    vocab[term] = t_idx
                rows.append(d_idx)
                cols.append(t_idx)
                tfs.append(float(tf))

        n_terms = len(vocab)
        avgdl = float(doc_lens.mean()) if n_docs > 0 else 1.0
        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        tf_arr = np.asarray(tfs, dtype=np.float32)

        df_arr = np.bincount(col_arr, minlength=n_terms).astype(np.float64)
        # Lucene-style non-negative IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
        idf = np.log(1.0 + (n_docs - df_arr + 0.5) / (df_arr + 0.5)).astype(np.float32)
        dl_norm = self.k1 * (1.0 - self.b + self.b * (doc_lens[row_arr] / max(avgdl, 1e-6)))
        weights = idf[col_arr] * (tf_arr * (self.k1 + 1.0)) / (tf_arr + dl_norm)

        self.vocab = vocab
        self.weight_csc = sparse.csc_matrix(
            (weights, (row_arr, col_arr)), shape=(n_docs, n_terms), dtype=np.float32
        )

    def search(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        import numpy as np
        from collections import Counter

        assert self.weight_csc is not None
        q_tokens = tokenize_bio_enhanced(
            query, remove_stopwords=self.remove_stopwords, stemmer=self.stemmer
        )
        if not q_tokens:
            return []
        scores = np.zeros(len(self.doc_ids), dtype=np.float32)
        indptr, indices, data = (
            self.weight_csc.indptr,
            self.weight_csc.indices,
            self.weight_csc.data,
        )
        for term, q_tf in Counter(q_tokens).items():
            t_idx = self.vocab.get(term)
            if t_idx is None:
                continue
            s, e = indptr[t_idx], indptr[t_idx + 1]
            scores[indices[s:e]] += (data[s:e] if q_tf == 1 else q_tf * data[s:e])

        nz = np.flatnonzero(scores > 0)
        if len(nz) == 0:
            return []
        k = min(top_k, len(nz))
        nz_scores = scores[nz]
        if len(nz) > k:
            part = np.argpartition(nz_scores, -k)[-k:]
            part = part[np.argsort(nz_scores[part])[::-1]]
            top_idx = nz[part]
        else:
            top_idx = nz[np.argsort(nz_scores)[::-1]]
        return [(self.doc_ids[int(i)], float(scores[i])) for i in top_idx]


def run_bm25s_benchmark(
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int = 100,
    custom_bio: bool = False,
    k1: float = 1.5,
    b: float = 0.75,
    title_boost: int = 1,
) -> Tuple[Dict[str, Dict[str, float]], float, float]:
    import bm25s

    try:
        import Stemmer

        stemmer = Stemmer.Stemmer("english")
    except ImportError:
        stemmer = None

    doc_ids = list(corpus.keys())
    doc_texts = [
        format_document(corpus[did], use_title=True, title_boost=title_boost)
        for did in doc_ids
    ]
    qids = list(queries.keys())
    q_texts = [queries[qid] for qid in qids]

    t0 = time.perf_counter()
    if custom_bio:
        corpus_tokens = [
            tokenize_bio_enhanced(t, remove_stopwords=True, stemmer=stemmer)
            for t in doc_texts
        ]
    else:
        corpus_tokens = bm25s.tokenize(
            doc_texts, stopwords="en", stemmer=stemmer, show_progress=False
        )
    retriever = bm25s.BM25(method="lucene", k1=k1, b=b)
    retriever.index(corpus_tokens, show_progress=False)
    build_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    if custom_bio:
        query_tokens = [
            tokenize_bio_enhanced(q, remove_stopwords=True, stemmer=stemmer)
            for q in q_texts
        ]
    else:
        query_tokens = bm25s.tokenize(
            q_texts, stopwords="en", stemmer=stemmer, show_progress=False
        )
    results, scores = retriever.retrieve(
        query_tokens, k=min(top_k, len(doc_ids)), show_progress=False
    )
    latency_ms = (time.perf_counter() - t1) * 1000.0 / max(len(qids), 1)

    run: Dict[str, Dict[str, float]] = {}
    for qi, qid in enumerate(qids):
        run[qid] = {
            doc_ids[int(d_idx)]: float(sc)
            for d_idx, sc in zip(results[qi], scores[qi])
            if float(sc) > 0.0
        }
    return run, build_s, latency_ms


def run_tantivy_benchmark(
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int = 100,
    greek_norm: bool = False,
    title_boost: float = 1.0,
) -> Tuple[Dict[str, Dict[str, float]], float, float]:
    import tantivy

    t0 = time.perf_counter()
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("doc_id", stored=True)
    schema_builder.add_text_field("title", stored=False, tokenizer_name="en_stem")
    schema_builder.add_text_field("abstract", stored=False, tokenizer_name="en_stem")
    schema = schema_builder.build()

    index = tantivy.Index(schema)  # In-memory RAM index
    writer = index.writer()
    for did, doc in corpus.items():
        title = doc.get("title", "") or ""
        abstract = doc.get("text", "") or ""
        if greek_norm:
            title = normalize_greek_and_ascii(title)
            abstract = normalize_greek_and_ascii(abstract)
        writer.add_document(
            tantivy.Document(doc_id=str(did), title=title, abstract=abstract)
        )
    writer.commit()
    index.reload()
    searcher = index.searcher()
    build_s = time.perf_counter() - t0

    field_boosts = {"title": float(title_boost), "abstract": 1.0}
    has_lenient = hasattr(index, "parse_query_lenient")

    run: Dict[str, Dict[str, float]] = {}
    t1 = time.perf_counter()
    for qid, qtext in queries.items():
        q_in = normalize_greek_and_ascii(qtext) if greek_norm else qtext
        if has_lenient:
            try:
                parsed = index.parse_query_lenient(
                    q_in,
                    default_field_names=["title", "abstract"],
                    field_boosts=field_boosts,
                )
            except TypeError:
                parsed = index.parse_query_lenient(q_in, ["title", "abstract"])
            q_obj = parsed[0] if isinstance(parsed, tuple) else parsed
        else:
            safe_q = _TANTIVY_SPECIAL_RE.sub(" ", q_in).strip()
            if not safe_q:
                run[qid] = {}
                continue
            try:
                q_obj = index.parse_query(
                    safe_q,
                    default_field_names=["title", "abstract"],
                    field_boosts=field_boosts,
                )
            except TypeError:
                q_obj = index.parse_query(safe_q, ["title", "abstract"])

        hits = searcher.search(q_obj, top_k).hits
        q_run: Dict[str, float] = {}
        for score, doc_addr in hits:
            retrieved = searcher.doc(doc_addr)
            did_vals = retrieved.get_all("doc_id")
            if did_vals:
                q_run[str(did_vals[0])] = float(score)
        run[qid] = q_run

    latency_ms = (time.perf_counter() - t1) * 1000.0 / max(len(queries), 1)
    return run, build_s, latency_ms


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    download_scifact(raw_dir, url=cfg["dataset"]["allenai_url"])
    corpus, dev_q, dev_qrels = load_scifact_split(raw_dir, split="dev", qrel_mode="cited")
    _, _, ev_qrels = load_scifact_split(raw_dir, split="dev", qrel_mode="evidence")
    print(f"Loaded allenai/scifact: {len(corpus)} docs, {len(dev_q)} dev claims.\n")

    rows: List[Dict] = []
    baseline_pq = None

    def record(
        name: str, run: Dict[str, Dict[str, float]], build_s: float, latency_ms: float
    ) -> None:
        nonlocal baseline_pq
        summary, pq = evaluate_run(dev_qrels, run)
        ev_summary, _ = evaluate_run(ev_qrels, run)
        p_val = None
        if baseline_pq is None:
            baseline_pq = pq
        else:
            sig = paired_significance_test(baseline_pq, pq, metric="nDCG@10")
            p_val = sig["p_ttest"]

        row = {
            "algorithm_and_implementation": name,
            "nDCG@10": round(summary["nDCG@10"], 4),
            "Verifiable_nDCG@10": round(ev_summary["nDCG@10"], 4),
            "P@1": round(summary["P@1"], 4),
            "Recall@10": round(summary["Recall@10"], 4),
            "Recall@50": round(summary["Recall@50"], 4),
            "MRR@10": round(summary["MRR@10"], 4),
            "MAP": round(summary["MAP"], 4),
            "build_s": round(build_s, 3),
            "latency_ms_q": round(latency_ms, 2),
            "p_vs_baseline": round(p_val, 5) if p_val is not None else "-",
        }
        rows.append(row)
        print(
            f"[{name:<44s}] nDCG@10={row['nDCG@10']:.4f} | Verif={row['Verifiable_nDCG@10']:.4f} "
            f"| R@10={row['Recall@10']:.4f} | R@50={row['Recall@50']:.4f} "
            f"| build={row['build_s']:.2f}s | {row['latency_ms_q']:.2f} ms/q | p={row['p_vs_baseline']}"
        )

    # 1. Okapi BM25 (CSC inverted index, default)
    t0 = time.perf_counter()
    bm_def = FastBM25Retriever(k1=1.5, b=0.75, use_title=True, title_boost=1, normalize_greek=False)
    bm_def.build_index(corpus)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    run_def = bm_def.batch_search(dev_q, top_k=100)
    lat = (time.perf_counter() - t1) * 1000.0 / len(dev_q)
    record("Okapi BM25 (CSC, default)", run_def, b_s, lat)

    # 2. Okapi BM25 (CSC inverted index, + Greek normalization)
    t0 = time.perf_counter()
    bm_gr = FastBM25Retriever(k1=1.5, b=0.75, use_title=True, title_boost=1, normalize_greek=True)
    bm_gr.build_index(corpus)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    run_gr = bm_gr.batch_search(dev_q, top_k=100)
    lat = (time.perf_counter() - t1) * 1000.0 / len(dev_q)
    record("Okapi BM25 (CSC, + Greek norm)", run_gr, b_s, lat)

    # 3. Lucene BM25 (CSC inverted index, NFKD + hyphen/CamelCase + optional Snowball Stemmer)
    try:
        import Stemmer
        opt_stemmer = Stemmer.Stemmer("english")
    except ImportError:
        opt_stemmer = None

    t0 = time.perf_counter()
    bm_enh = EnhancedFastBM25(k1=1.5, b=0.75, use_title=True, title_boost=1, stemmer=opt_stemmer)
    bm_enh.build_index(corpus)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    run_enh = bm_enh.batch_search(dev_q, top_k=100)
    lat = (time.perf_counter() - t1) * 1000.0 / len(dev_q)
    lbl = (
        "Lucene BM25 (CSC, NFKD + split + Snowball)"
        if opt_stemmer
        else "Lucene BM25 (CSC, NFKD + split)"
    )
    record(lbl, run_enh, b_s, lat)

    # 4 & 5. Lucene BM25 via bm25s
    try:
        import bm25s  # noqa: F401

        run_s1, b_s, lat = run_bm25s_benchmark(corpus, dev_q, top_k=100, custom_bio=False)
        record("Lucene BM25 (bm25s, default + Snowball)", run_s1, b_s, lat)

        run_s2, b_s, lat = run_bm25s_benchmark(corpus, dev_q, top_k=100, custom_bio=True)
        record("Lucene BM25 (bm25s, NFKD + split + Snowball)", run_s2, b_s, lat)
    except ImportError:
        print("\n[Skip] bm25s not installed. Install with: pip install bm25s PyStemmer")

    # 6 & 7. Lucene BM25 via Tantivy
    try:
        import tantivy  # noqa: F401

        run_t1, b_s, lat = run_tantivy_benchmark(
            corpus, dev_q, top_k=100, greek_norm=False, title_boost=1.0
        )
        record("Lucene BM25 (Tantivy, en_stem, 2 fields)", run_t1, b_s, lat)

        run_t2, b_s, lat = run_tantivy_benchmark(
            corpus, dev_q, top_k=100, greek_norm=True, title_boost=2.0
        )
        record("Lucene BM25 (Tantivy, en_stem + Greek, title*2)", run_t2, b_s, lat)
    except ImportError:
        print("\n[Skip] tantivy not installed. Install with: pip install tantivy")

    df = pd.DataFrame(rows)
    out_csv = results_dir / "bm25_engines_benchmark.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved benchmark table -> {out_csv}")


if __name__ == "__main__":
    main()
