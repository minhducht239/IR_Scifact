"""Step 2: Build and cache BM25 and Dense FAISS indexes (Qwen3-Embedding-0.6B & multilingual-e5-base)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import load_corpus
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    indexes_dir.mkdir(parents=True, exist_ok=True)

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    corpus = load_corpus(raw_dir)
    print(f"Loaded corpus with {len(corpus)} documents.")

    # 1. BM25 (title + abstract)
    bcfg = cfg["bm25"]
    bm25_dir = indexes_dir / "bm25"
    if not (bm25_dir / "bm25_index.pkl").exists():
        t0 = time.perf_counter()
        bm25 = BM25Retriever(
            k1=bcfg["k1"],
            b=bcfg["b"],
            use_title=bcfg["use_title"],
            title_boost=bcfg["title_boost"],
        )
        bm25.build_index(corpus)
        bm25.save(bm25_dir)
        print(f"Built BM25 (title+abstract) index in {time.perf_counter() - t0:.2f}s -> {bm25_dir}")
    else:
        print(f"BM25 index already exists at {bm25_dir}, skipping.")

    # 2. BM25 (abstract only, for ablation)
    bm25_notitle_dir = indexes_dir / "bm25_notitle"
    if not (bm25_notitle_dir / "bm25_index.pkl").exists():
        t0 = time.perf_counter()
        bm25_nt = BM25Retriever(
            k1=bcfg["k1"],
            b=bcfg["b"],
            use_title=False,
            title_boost=1,
        )
        bm25_nt.build_index(corpus)
        bm25_nt.save(bm25_notitle_dir)
        print(f"Built BM25 (abstract-only) index in {time.perf_counter() - t0:.2f}s -> {bm25_notitle_dir}")

    # 3. Dense FAISS indexes
    for model_key, mcfg in cfg["dense_models"].items():
        out_dir = indexes_dir / model_key
        if (out_dir / "faiss.index").exists():
            print(f"Dense index '{model_key}' already exists at {out_dir}, skipping.")
            continue
        print(f"\nBuilding dense index '{model_key}' ({mcfg['model_name']}) ...")
        t0 = time.perf_counter()
        ret = DenseRetriever(
            model_name=mcfg["model_name"],
            query_instruction=mcfg["query_instruction"],
            doc_prefix=mcfg["doc_prefix"],
            pooling=mcfg["pooling"],
            max_length=mcfg["max_length"],
            batch_size=mcfg["batch_size"],
            normalize=mcfg["normalize"],
            fp16=mcfg["fp16"],
        )
        embeddings = ret.build_index(corpus, use_title=True, show_progress=True)
        ret.save_index(out_dir, embeddings=embeddings)
        elapsed = time.perf_counter() - t0
        print(
            f"Built '{model_key}' index: shape={embeddings.shape} in {elapsed:.1f}s -> {out_dir}"
        )
        ret.unload_encoder()


if __name__ == "__main__":
    main()
