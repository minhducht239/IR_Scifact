"""Step 3: Run full EN-EN retrieval benchmarks, ablations, and statistical significance tests."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import load_scifact_split
from src.evaluation.metrics import (
    evaluate_run,
    load_run,
    paired_significance_test,
    save_run,
)
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import fuse_runs


def _eval_and_record(
    name: str,
    qrels: Dict[str, Dict[str, int]],
    run: Dict[str, Dict[str, float]],
    latency_ms: float,
    eval_cfg: Dict,
    runs_dir: Path,
    save_key: str,
    all_summaries: List[Dict],
    all_per_query: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, float]:
    summary, per_q = evaluate_run(
        qrels,
        run,
        ndcg_ks=eval_cfg["ndcg_ks"],
        precision_ks=eval_cfg["precision_ks"],
        recall_ks=eval_cfg["recall_ks"],
        mrr_k=eval_cfg["mrr_k"],
        map_k=eval_cfg["map_k"],
    )
    save_run(run, runs_dir / f"{save_key}.json")
    row = {"config": name, "save_key": save_key, "latency_ms_per_query": round(latency_ms, 2)}
    row.update({k: round(v, 4) for k, v in summary.items()})
    all_summaries.append(row)
    all_per_query[save_key] = per_q
    print(
        f"  [{name}] nDCG@10={summary['nDCG@10']:.4f} | P@1={summary['P@1']:.4f} | "
        f"R@10={summary['Recall@10']:.4f} | R@50={summary['Recall@50']:.4f} | "
        f"MRR@10={summary['MRR@10']:.4f} | MAP={summary['MAP']:.4f} | {latency_ms:.1f} ms/q"
    )
    return summary


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg["evaluation"]
    hyb_cfg = cfg["hybrid"]
    top_k = eval_cfg["top_k_retrieve"]

    corpus, train_queries, train_qrels = load_scifact_split(raw_dir, split="train")
    _, test_queries, test_qrels = load_scifact_split(raw_dir, split="test")
    n_test = len(test_queries)
    print(f"Loaded SciFact: corpus={len(corpus)}, train={len(train_queries)}, test={n_test}")

    main_rows: List[Dict] = []
    ablation_rows: List[Dict] = []
    per_query_map: Dict[str, Dict[str, Dict[str, float]]] = {}

    # ------------------------------------------------------------------
    # 1. Sparse Retrieval: BM25
    # ------------------------------------------------------------------
    print("\n--- Stage 1a: BM25 ---")
    bm25_nt = BM25Retriever.load(indexes_dir / "bm25_notitle")
    t0 = time.perf_counter()
    run_bm25_nt = bm25_nt.batch_search(test_queries, top_k=top_k)
    lat_bm25_nt = (time.perf_counter() - t0) * 1000 / n_test
    _eval_and_record(
        "BM25 (abstract only)",
        test_qrels,
        run_bm25_nt,
        lat_bm25_nt,
        eval_cfg,
        runs_dir,
        "bm25_notitle",
        ablation_rows,
        per_query_map,
    )

    bm25 = BM25Retriever.load(indexes_dir / "bm25")
    t0 = time.perf_counter()
    run_bm25 = bm25.batch_search(test_queries, top_k=top_k)
    lat_bm25 = (time.perf_counter() - t0) * 1000 / n_test
    _eval_and_record(
        "BM25 (title+abstract)",
        test_qrels,
        run_bm25,
        lat_bm25,
        eval_cfg,
        runs_dir,
        "bm25",
        main_rows,
        per_query_map,
    )
    run_bm25_train = bm25.batch_search(train_queries, top_k=top_k)

    # ------------------------------------------------------------------
    # 2. Dense Retrieval: mE5-base and Qwen3-Embedding-0.6B
    # ------------------------------------------------------------------
    print("\n--- Stage 1b: Dense Retrieval ---")
    dense_runs_test: Dict[str, Dict[str, Dict[str, float]]] = {}
    dense_runs_train: Dict[str, Dict[str, Dict[str, float]]] = {}
    dense_latencies: Dict[str, float] = {}

    for model_key, mcfg in cfg["dense_models"].items():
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
        ret.load_index(indexes_dir / model_key)

        # Warmup one query for accurate latency measurement
        _ = ret.search(next(iter(test_queries.values())), top_k=top_k)
        t0 = time.perf_counter()
        run_d = ret.batch_search(test_queries, top_k=top_k, show_progress=True)
        lat_d = (time.perf_counter() - t0) * 1000 / n_test
        dense_runs_test[model_key] = run_d
        dense_latencies[model_key] = lat_d

        label = f"Dense ({mcfg['model_name'].split('/')[-1]})"
        _eval_and_record(
            label,
            test_qrels,
            run_d,
            lat_d,
            eval_cfg,
            runs_dir,
            f"dense_{model_key}",
            main_rows,
            per_query_map,
        )

        if model_key == "qwen3_emb":
            dense_runs_train[model_key] = ret.batch_search(
                train_queries, top_k=top_k, show_progress=True
            )

        ret.unload_encoder()

    # ------------------------------------------------------------------
    # 3. Hybrid Search: RRF & Linear Score Fusion (alpha tuned on train!)
    # ------------------------------------------------------------------
    print("\n--- Stage 1c: Hybrid Fusion (Tuning alpha on train split, evaluating on test) ---")
    best_alpha = hyb_cfg["default_alpha"]
    best_train_ndcg = -1.0
    alpha_sweep_rows: List[Dict] = []

    for alpha in hyb_cfg["linear_alphas"]:
        tr_fused = fuse_runs(
            run_bm25_train,
            dense_runs_train["qwen3_emb"],
            method="linear",
            alpha=alpha,
            norm="minmax",
            top_k=top_k,
        )
        tr_sum, _ = evaluate_run(train_qrels, tr_fused)
        te_fused = fuse_runs(
            run_bm25,
            dense_runs_test["qwen3_emb"],
            method="linear",
            alpha=alpha,
            norm="minmax",
            top_k=top_k,
        )
        te_sum, _ = evaluate_run(test_qrels, te_fused)
        alpha_sweep_rows.append(
            {
                "alpha_dense": alpha,
                "train_nDCG@10": round(tr_sum["nDCG@10"], 4),
                "test_nDCG@10": round(te_sum["nDCG@10"], 4),
                "test_Recall@10": round(te_sum["Recall@10"], 4),
                "test_Recall@50": round(te_sum["Recall@50"], 4),
            }
        )
        if tr_sum["nDCG@10"] > best_train_ndcg:
            best_train_ndcg = tr_sum["nDCG@10"]
            best_alpha = alpha

    print(f"  Best linear fusion alpha on train split: alpha={best_alpha} (train nDCG@10={best_train_ndcg:.4f})")
    pd.DataFrame(alpha_sweep_rows).to_csv(results_dir / "ablation_alpha_sweep.csv", index=False)

    # Hybrid RRF (BM25 + Qwen3-Emb) — primary
    t0 = time.perf_counter()
    run_hybrid_rrf_qwen = fuse_runs(
        run_bm25, dense_runs_test["qwen3_emb"], method="rrf", rrf_k=hyb_cfg["rrf_k"], top_k=top_k
    )
    lat_fuse = (time.perf_counter() - t0) * 1000 / n_test
    lat_hyb_qwen = lat_bm25 + dense_latencies["qwen3_emb"] + lat_fuse
    _eval_and_record(
        f"Hybrid RRF (BM25 + Qwen3-Emb, k={hyb_cfg['rrf_k']})",
        test_qrels,
        run_hybrid_rrf_qwen,
        lat_hyb_qwen,
        eval_cfg,
        runs_dir,
        "hybrid_rrf_qwen3",
        main_rows,
        per_query_map,
    )

    # Hybrid RRF k ablation
    for rrf_k in hyb_cfg["rrf_k_ablation"]:
        r_k = fuse_runs(
            run_bm25, dense_runs_test["qwen3_emb"], method="rrf", rrf_k=rrf_k, top_k=top_k
        )
        _eval_and_record(
            f"Hybrid RRF (BM25 + Qwen3-Emb, k={rrf_k})",
            test_qrels,
            r_k,
            lat_hyb_qwen,
            eval_cfg,
            runs_dir,
            f"hybrid_rrf_qwen3_k{rrf_k}",
            ablation_rows,
            per_query_map,
        )

    # Hybrid Linear Min-Max (tuned alpha) & Z-score
    run_hybrid_lin_mm = fuse_runs(
        run_bm25,
        dense_runs_test["qwen3_emb"],
        method="linear",
        alpha=best_alpha,
        norm="minmax",
        top_k=top_k,
    )
    _eval_and_record(
        f"Hybrid Linear Min-Max (BM25 + Qwen3-Emb, α={best_alpha})",
        test_qrels,
        run_hybrid_lin_mm,
        lat_hyb_qwen,
        eval_cfg,
        runs_dir,
        "hybrid_linear_minmax_qwen3",
        main_rows,
        per_query_map,
    )

    run_hybrid_lin_z = fuse_runs(
        run_bm25,
        dense_runs_test["qwen3_emb"],
        method="linear",
        alpha=best_alpha,
        norm="zscore",
        top_k=top_k,
    )
    _eval_and_record(
        f"Hybrid Linear Z-Score (BM25 + Qwen3-Emb, α={best_alpha})",
        test_qrels,
        run_hybrid_lin_z,
        lat_hyb_qwen,
        eval_cfg,
        runs_dir,
        "hybrid_linear_zscore_qwen3",
        ablation_rows,
        per_query_map,
    )

    # Hybrid RRF (BM25 + mE5-base)
    run_hybrid_rrf_me5 = fuse_runs(
        run_bm25, dense_runs_test["me5_base"], method="rrf", rrf_k=hyb_cfg["rrf_k"], top_k=top_k
    )
    lat_hyb_me5 = lat_bm25 + dense_latencies["me5_base"] + lat_fuse
    _eval_and_record(
        f"Hybrid RRF (BM25 + mE5-base, k={hyb_cfg['rrf_k']})",
        test_qrels,
        run_hybrid_rrf_me5,
        lat_hyb_me5,
        eval_cfg,
        runs_dir,
        "hybrid_rrf_me5",
        main_rows,
        per_query_map,
    )

    # ------------------------------------------------------------------
    # 4. Stage 2: Cross-Encoder Reranking (bge-reranker-base & Qwen3-Reranker-0.6B)
    # ------------------------------------------------------------------
    print("\n--- Stage 2: Cross-Encoder Reranking ---")
    default_top_n = eval_cfg["rerank_top_n"]

    def _rerank_with_cache(
        reranker: CrossEncoderReranker,
        queries: Dict[str, str],
        base_run: Dict[str, Dict[str, float]],
        top_n: int,
        score_cache: Dict[tuple, float],
        desc: str,
    ):
        """Pointwise cross-encoder reranking with (qid, doc_id) score cache for identical exact results."""
        missing_keys = []
        missing_pairs = []
        head_map = {}
        tail_map = {}

        for qid, qtext in queries.items():
            sorted_cands = sorted(base_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
            head = sorted_cands[:top_n]
            tail = sorted_cands[top_n:]
            head_map[qid] = head
            tail_map[qid] = tail
            for did, _ in head:
                key = (qid, did)
                if key not in score_cache:
                    score_cache[key] = 0.0  # placeholder to deduplicate within batch
                    missing_keys.append(key)
                    d = corpus[did]
                    doc_text = f"{d['title']}\n{d['text']}" if d["title"] else d["text"]
                    missing_pairs.append((qtext, doc_text))

        scored_now = len(missing_pairs)
        t0 = time.perf_counter()
        if missing_pairs:
            print(f"  Scoring {scored_now} unique (query, doc) pairs for {desc} ...")
            bs_chunk = max(reranker.batch_size * 64, 512)
            all_scores = []
            for s in tqdm(range(0, len(missing_pairs), bs_chunk), desc=desc):
                all_scores.extend(reranker.score_pairs(missing_pairs[s : s + bs_chunk]))
            for key, sc in zip(missing_keys, all_scores):
                score_cache[key] = float(sc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pair = elapsed_ms / scored_now if scored_now > 0 else None

        reranked: Dict[str, Dict[str, float]] = {}
        for qid in queries:
            head = head_map[qid]
            tail = tail_map[qid]
            scored_head = sorted(
                [(did, score_cache[(qid, did)]) for did, _ in head],
                key=lambda x: x[1],
                reverse=True,
            )
            res: Dict[str, float] = {did: float(sc) for did, sc in scored_head}
            if tail:
                min_sc = (scored_head[-1][1] if scored_head else 0.0) - 1.0
                for idx, (did, _) in enumerate(tail, start=1):
                    res[did] = float(min_sc - 1e-4 * idx)
            reranked[qid] = res

        return reranked, ms_per_pair

    for r_key, rcfg in cfg["rerankers"].items():
        short_r = rcfg["model_name"].split("/")[-1]
        reranker = CrossEncoderReranker(
            model_name=rcfg["model_name"],
            reranker_type=rcfg["type"],
            instruction=rcfg.get("instruction", ""),
            max_length=rcfg["max_length"],
            batch_size=rcfg["batch_size"],
            fp16=rcfg["fp16"],
        )
        score_cache: Dict[tuple, float] = {}

        # Score Hybrid Top-100 FIRST so we get exact ms_per_pair and cache covers N=20, 50, 100!
        max_n = max(eval_cfg["rerank_top_n_ablation"])
        run_hyb_max, ms_per_pair = _rerank_with_cache(
            reranker, test_queries, run_hybrid_rrf_qwen, max_n, score_cache, f"Hybrid + {short_r} (N={max_n})"
        )
        ms_per_pair = ms_per_pair or 0.0

        # Full Pipeline: Hybrid RRF + Reranker across Top-N sensitivity {20, 50, 100}
        for top_n in eval_cfg["rerank_top_n_ablation"]:
            if top_n == max_n:
                run_hyb_rr = run_hyb_max
            else:
                run_hyb_rr, _ = _rerank_with_cache(
                    reranker, test_queries, run_hybrid_rrf_qwen, top_n, score_cache, f"Hybrid + {short_r} (N={top_n})"
                )
            lat_rr_h = ms_per_pair * top_n
            target_list = main_rows if top_n == default_top_n else ablation_rows
            _eval_and_record(
                f"Hybrid RRF + {short_r} (N={top_n})",
                test_qrels,
                run_hyb_rr,
                lat_hyb_qwen + lat_rr_h,
                eval_cfg,
                runs_dir,
                f"hybrid_rrf_qwen3_rerank_{r_key}_n{top_n}",
                target_list,
                per_query_map,
            )
            if top_n == default_top_n:
                ablation_rows.append(main_rows[-1])

        # (a) Ablation: BM25 + Reranker (N=50)
        run_bm25_rr, _ = _rerank_with_cache(
            reranker, test_queries, run_bm25, default_top_n, score_cache, f"BM25 + {short_r} (N={default_top_n})"
        )
        _eval_and_record(
            f"BM25 + {short_r} (N={default_top_n})",
            test_qrels,
            run_bm25_rr,
            lat_bm25 + ms_per_pair * default_top_n,
            eval_cfg,
            runs_dir,
            f"bm25_rerank_{r_key}",
            ablation_rows,
            per_query_map,
        )

        # (b) Ablation: Dense (Qwen3) + Reranker (N=50)
        run_dense_rr, _ = _rerank_with_cache(
            reranker, test_queries, dense_runs_test["qwen3_emb"], default_top_n, score_cache, f"Dense + {short_r} (N={default_top_n})"
        )
        _eval_and_record(
            f"Dense (Qwen3-Emb) + {short_r} (N={default_top_n})",
            test_qrels,
            run_dense_rr,
            dense_latencies["qwen3_emb"] + ms_per_pair * default_top_n,
            eval_cfg,
            runs_dir,
            f"dense_qwen3_rerank_{r_key}",
            ablation_rows,
            per_query_map,
        )

        reranker.unload()

    # ------------------------------------------------------------------
    # 5. Paired Statistical Significance Tests
    # ------------------------------------------------------------------
    print("\n--- Statistical Significance Tests (Paired t-test & Wilcoxon on nDCG@10) ---")
    comparisons = [
        ("bm25", "dense_qwen3_emb", "Dense (Qwen3) vs BM25"),
        ("bm25", "hybrid_rrf_qwen3", "Hybrid RRF vs BM25"),
        ("dense_qwen3_emb", "hybrid_rrf_qwen3", "Hybrid RRF vs Dense (Qwen3)"),
        ("hybrid_rrf_qwen3", "hybrid_rrf_qwen3_rerank_bge_base_n50", "Hybrid + bge-reranker vs Hybrid"),
        ("hybrid_rrf_qwen3", "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50", "Hybrid + Qwen3-Reranker vs Hybrid"),
        ("hybrid_rrf_qwen3_rerank_bge_base_n50", "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50", "Qwen3-Reranker vs bge-reranker"),
    ]
    sig_rows: List[Dict] = []
    for key_a, key_b, label in comparisons:
        if key_a in per_query_map and key_b in per_query_map:
            res = paired_significance_test(
                per_query_map[key_a], per_query_map[key_b], metric="nDCG@10"
            )
            res["comparison"] = label
            sig_rows.append(res)
            print(
                f"  {label}: delta={res['delta']:+.4f}, p_ttest={res['p_ttest']:.4g}, "
                f"p_wilcoxon={res['p_wilcoxon']:.4g} (W={res['wins_b']}/L={res['losses_b']}/T={res['ties']})"
            )

    # Save tables
    main_df = pd.DataFrame(main_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    sig_df = pd.DataFrame(sig_rows)

    main_df.to_csv(results_dir / "metrics_summary.csv", index=False)
    ablation_df.to_csv(results_dir / "ablation_sensitivity.csv", index=False)
    sig_df.to_csv(results_dir / "significance_tests.csv", index=False)

    with open(results_dir / "per_query_metrics.json", "w", encoding="utf-8") as f:
        json.dump(per_query_map, f)

    print(f"\nSaved all results to {results_dir}")


if __name__ == "__main__":
    main()
