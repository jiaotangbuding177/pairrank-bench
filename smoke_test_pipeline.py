"""
Simple end-to-end smoke test for PairRank-Bench v2.

Defaults:
- first 10 annotated queries
- all enabled evaluation models from config/models.yaml
- critic from config/critic.yaml
- one sampled dimension per query for judging
- full multi-dimension distribution on persistence
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_v2_full_evaluation import V2Evaluator
from models import ScheduledMatch


NOISY_LOGGERS = [
    "response_generator",
    "query_manager",
    "httpx",
    "httpcore",
    "openai",
]


def build_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("smoke_test_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # Keep the terminal focused on battle progress instead of cache / transport chatter.
    for logger_name in NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    return logger


def select_sampled_dimension(query, preferred_dimension: str = "") -> str:
    if preferred_dimension and preferred_dimension in query.capability_mask:
        return preferred_dimension
    if "semantic_coherence" in query.capability_mask:
        return "semantic_coherence"
    return query.capability_mask[0]


def format_match_terminal_summary(result) -> str:
    if result.final_winner == "A":
        winner = result.model_a
    elif result.final_winner == "B":
        winner = result.model_b
    else:
        winner = "TIE"

    return (
        f"Battle result | query={result.query_id} | {result.model_a} vs {result.model_b} "
        f"| winner={winner} | confidence={result.final_confidence:.3f} "
        f"| prob={result.final_preference_prob:.3f} | mle={result.used_for_mle} "
        f"| reason={result.decision_reason}"
    )


def run_smoke_test(
    query_limit: int,
    db_path: str,
    output_path: str,
    log_path: str,
    preferred_dimension: str = "",
) -> None:
    logger = build_logger(log_path)
    logger.info("=" * 80)
    logger.info("PairRank-Bench v2 smoke test")
    logger.info("query_limit=%s", query_limit)
    logger.info("=" * 80)

    evaluator = V2Evaluator(
        db_path=db_path,
        query_file="data/queries/benchmark_all_annotated.jsonl",
        models_config={},
        use_bidirectional=True,
    )

    model_names = evaluator.list_available_models()
    logger.info("Enabled evaluation models: %s", ", ".join(model_names))
    evaluator.initialize_models(model_names)

    queries = evaluator._load_annotated_queries("data/queries/benchmark_all_annotated.jsonl")[:query_limit]
    if not queries:
        raise RuntimeError("No queries available for smoke test")

    total_matches = 0
    total_success = 0
    executed_matches: List[dict] = []

    for query in queries:
        sampled_dimension = select_sampled_dimension(query, preferred_dimension)
        logger.info(
            "Query %s | sampled_dimension=%s | active_dimensions=%s",
            query.query_id,
            sampled_dimension,
            ",".join(query.capability_mask),
        )

        for index, model_a in enumerate(model_names):
            for model_b in model_names[index + 1:]:
                total_matches += 1
                scheduled_match = ScheduledMatch(
                    match_id=f"smoke-{query.query_id}-{model_a}-vs-{model_b}",
                    model_a=model_a,
                    model_b=model_b,
                    query=query,
                    sampled_dimension=sampled_dimension,
                    priority_score=1.0,
                )
                result = evaluator.match_executor.execute_match(scheduled_match)
                if result is None:
                    logger.warning("Match failed: %s vs %s @ query %s", model_a, model_b, query.query_id)
                    continue

                total_success += 1
                logger.info(format_match_terminal_summary(result))
                executed_matches.append(
                    {
                        "match_id": result.match_id,
                        "query_id": result.query_id,
                        "sampled_dimension": result.sampled_dimension,
                        "active_dimensions": result.active_dimensions,
                        "model_a": result.model_a,
                        "model_b": result.model_b,
                        "outcome": result.outcome.value,
                        "final_winner": result.final_winner,
                        "final_preference_prob": result.final_preference_prob,
                        "final_confidence": result.final_confidence,
                        "entropy": result.entropy,
                        "confidence_weight": result.confidence_weight,
                        "is_consistent": result.is_consistent,
                        "used_for_mle": result.used_for_mle,
                        "decision_reason": result.decision_reason,
                    }
                )

    solved_dimensions = sorted(
        {
            dimension
            for query in queries
            for dimension in query.capability_mask
        }
    )
    logger.info("Solving MLE for %s dimensions", len(solved_dimensions))

    leaderboards = {}
    for dimension in solved_dimensions:
        leaderboard = evaluator.leaderboard_generator.generate_capability_leaderboard(
            capability=dimension,
            force_resolve=True,
        )
        leaderboards[dimension] = [
            {
                "rank": entry.rank,
                "model_name": entry.model_name,
                "beta_score": entry.beta_score,
                "display_score": entry.display_score,
                "win_rate": entry.win_rate,
                "tie_rate": entry.tie_rate,
                "match_count": entry.match_count,
                "confidence_level": entry.confidence_level,
            }
            for entry in leaderboard.entries
        ]

    payload = {
        "config": {
            "query_limit": query_limit,
            "models": model_names,
            "db_path": db_path,
            "preferred_dimension": preferred_dimension,
        },
        "summary": {
            "queries_used": len(queries),
            "matches_attempted": total_matches,
            "matches_succeeded": total_success,
            "dimensions_solved": solved_dimensions,
        },
        "matches": executed_matches,
        "leaderboards": leaderboards,
    }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    logger.info("Smoke test finished: success=%s/%s", total_success, total_matches)
    logger.info("Results written to %s", output_path)


def main():
    parser = argparse.ArgumentParser(description="Run a simple PairRank-Bench v2 smoke test")
    parser.add_argument("--query-limit", type=int, default=10, help="Number of queries to use")
    parser.add_argument(
        "--db-path",
        default="data/database/pairrank_smoke_test.db",
        help="Database file for the smoke test",
    )
    parser.add_argument(
        "--output",
        default="data/smoke_test_results.json",
        help="Result json output path",
    )
    parser.add_argument(
        "--log",
        default="logs/smoke_test_pipeline.log",
        help="Log output path",
    )
    parser.add_argument(
        "--preferred-dimension",
        default="",
        help="Optional preferred judging dimension, e.g. semantic_coherence",
    )
    args = parser.parse_args()

    os.makedirs(Path(args.log).parent, exist_ok=True)
    os.makedirs(Path(args.output).parent, exist_ok=True)
    os.makedirs(Path(args.db_path).parent, exist_ok=True)

    run_smoke_test(
        query_limit=args.query_limit,
        db_path=args.db_path,
        output_path=args.output,
        log_path=args.log,
        preferred_dimension=args.preferred_dimension,
    )


if __name__ == "__main__":
    main()
