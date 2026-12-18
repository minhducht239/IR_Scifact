"""Interactive & One-Shot CLI for real-time SciFact IR querying (EN & VI).

Examples:
  # Interactive mode (loads models once onto GPU, query repeatedly):
  python scripts/query_cli.py

  # One-shot English or Vietnamese query:
  python scripts/query_cli.py -q "Vitamin D supplementation reduces respiratory infection risk."
  python scripts/query_cli.py -q "Khả năng chuyển hóa tamoxifen của bệnh nhân ung thư vú ảnh hưởng đến kết quả điều trị." --compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import SciFactSearchPipeline


def print_result(res: dict, show_abstract_snippet: bool = False) -> None:
    print(
        f"\n[Mode: {res['mode']} | Dense: {res['dense_key']} | Reranker: {res['reranker_key']}] "
        f"Latency: Stage1={res['latency_stage1_ms']:.1f}ms | "
        f"Rerank={res['latency_rerank_ms']:.1f}ms | "
        f"Sentence={res['latency_sentence_ms']:.1f}ms | "
        f"Verify={res.get('latency_verify_ms', 0.0):.1f}ms | "
        f"Total={res['latency_total_ms']:.1f}ms"
    )
    verdict = res.get("verdict")
    if verdict:
        pr = verdict["probs"]
        print(
            f"  Verdict (Stage 4): [{verdict['label']}] conf={verdict['confidence']:.2%} "
            f"(SUP={pr['SUPPORT']:.3f}, CON={pr['CONTRADICT']:.3f}, NEI={pr['NEI']:.3f}) "
            f"based on [Doc {verdict['doc_id']}]"
        )
    print("-" * 88)
    for h in res["hits"]:
        delta_str = ""
        if res["reranker_key"] and h["stage1_rank"] is not None:
            d = h["rank_delta"]
            arrow = f"+{d}" if d > 0 else f"{d}"
            delta_str = f", Stage1=#{h['stage1_rank']} ({arrow})"
        bm_str = f"BM25=#{h['bm25_rank']}" if h["bm25_rank"] else "BM25=-"
        dn_str = f"Dense=#{h['dense_rank']}" if h["dense_rank"] else "Dense=-"
        st = h.get("stance")
        st_str = f" | [{st['label']} {st['confidence']:.2f}]" if st else ""
        print(
            f"  #{h['rank']} [Doc {h['doc_id']}] score={h['final_score']:.4f} "
            f"({bm_str}, {dn_str}{delta_str}){st_str}"
        )
        print(f"      Title: {h['title']}")
        if show_abstract_snippet:
            snippet = h["text"][:220] + ("..." if len(h["text"]) > 220 else "")
            print(f"      Abstract: {snippet}")

    ev_sents = res.get("evidence_sentences") or []
    if ev_sents:
        print("\n  Top Evidence Sentences (Stage 3):")
        for idx, ev in enumerate(ev_sents, start=1):
            print(
                f"    {idx}. [Doc {ev['doc_id']} (Rank #{ev['doc_rank']}), "
                f"sent #{ev['sent_idx']}, score={ev['score']:.4f} ({ev['scorer']})] "
                f"{ev['sentence']}"
            )
    print("-" * 88)


def run_query(pipeline: SciFactSearchPipeline, query: str, args: argparse.Namespace) -> None:
    if args.compare:
        print(f"\n>>> QUERY: {query}")
        print("\n[A] BASELINE: BM25 Only")
        res_b = pipeline.search(
            query,
            mode="bm25",
            top_k=args.top_k,
            with_evidence_sentences=not args.no_sentences,
            evidence_top_k_abstracts=3,
            evidence_top_k_sentences=args.top_sentences,
        )
        print_result(res_b, show_abstract_snippet=args.snippet)

        print(f"\n[B] FULL PIPELINE: {args.mode} ({args.dense} + {args.reranker})")
        res_f = pipeline.search(
            query,
            mode=args.mode,
            dense_key=args.dense,
            reranker_key=args.reranker,
            fusion_method=args.fusion,
            rerank_top_n=args.rerank_n,
            top_k=args.top_k,
            with_evidence_sentences=not args.no_sentences,
            evidence_top_k_abstracts=3,
            evidence_top_k_sentences=args.top_sentences,
            with_label_prediction=not args.no_verify,
        )
        print_result(res_f, show_abstract_snippet=args.snippet)
    else:
        print(f"\n>>> QUERY: {query}")
        res = pipeline.search(
            query,
            mode=args.mode,
            dense_key=args.dense,
            reranker_key=args.reranker,
            fusion_method=args.fusion,
            rerank_top_n=args.rerank_n,
            top_k=args.top_k,
            with_evidence_sentences=not args.no_sentences,
            evidence_top_k_abstracts=3,
            evidence_top_k_sentences=args.top_sentences,
            with_label_prediction=not args.no_verify,
        )
        print_result(res, show_abstract_snippet=args.snippet)


def main() -> None:
    parser = argparse.ArgumentParser(description="SciFact IR Real-Time Query CLI (EN & VI)")
    parser.add_argument("-q", "--query", type=str, default=None, help="Single query to run (omit for interactive REPL)")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid_rerank",
        choices=["bm25", "dense", "hybrid", "dense_rerank", "hybrid_rerank"],
    )
    parser.add_argument("--dense", type=str, default="qwen3_emb", choices=["qwen3_emb", "me5_base"])
    parser.add_argument("--reranker", type=str, default="qwen3_reranker", choices=["qwen3_reranker", "bge_base"])
    parser.add_argument("--fusion", type=str, default="rrf", choices=["rrf", "linear"])
    parser.add_argument("--rerank-n", type=int, default=20, help="Top-N abstracts passed to Cross-Encoder (default: 20)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of abstracts to display (default: 5)")
    parser.add_argument("--top-sentences", type=int, default=3, help="Number of evidence sentences (default: 3)")
    parser.add_argument("--no-sentences", action="store_true", help="Skip Stage-3 sentence evidence ranking")
    parser.add_argument("--no-verify", action="store_true", help="Skip Stage-4 NLI stance verification")
    parser.add_argument("--compare", action="store_true", help="Compare BM25 baseline vs selected full pipeline")
    parser.add_argument("--snippet", action="store_true", help="Also print abstract snippet under each title")
    args = parser.parse_args()

    pipeline = SciFactSearchPipeline()
    print(f"Loaded allenai/scifact corpus: {len(pipeline.corpus)} abstracts.")

    if args.query:
        run_query(pipeline, args.query.strip(), args)
        return

    print("\n=== SciFact IR Interactive CLI (EN & VI) ===")
    print("Commands: /mode <bm25|dense|hybrid|dense_rerank|hybrid_rerank>, /compare, /quit")
    while True:
        try:
            q = input("\nQuery (EN/VI)> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q:
            continue
        if q.lower() in ("/quit", "/exit", "exit", "quit"):
            break
        if q.startswith("/mode "):
            new_mode = q.split(maxsplit=1)[1].strip()
            if new_mode in ("bm25", "dense", "hybrid", "dense_rerank", "hybrid_rerank"):
                args.mode = new_mode
                print(f"Switched mode -> {args.mode}")
            else:
                print("Invalid mode. Choose: bm25, dense, hybrid, dense_rerank, hybrid_rerank")
            continue
        if q == "/compare":
            args.compare = not args.compare
            print(f"Compare mode -> {'ON' if args.compare else 'OFF'}")
            continue
        run_query(pipeline, q, args)


if __name__ == "__main__":
    main()
