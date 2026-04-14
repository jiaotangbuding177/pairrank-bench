"""
Retry only the missing battle records in an existing PairRank-Bench v2 database.

Use cases:
- a full run finished with less than the expected number of matches
- you want to fill only the failed / missing battles without rerunning the whole benchmark

Behavior:
- reuses cached responses from data/responses
- checks the existing SQLite database for missing (query_id, model_a, model_b) pairs
- executes only the missing battles
- safe to rerun; already existing battles are skipped
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database_manager import DatabaseManager
from manual_review_workflow import _collect_all_dimensions, _dump_domain_leaderboards, _dump_leaderboards
from match_storage import MatchStorage
from run_v2_full_evaluation import V2Evaluator
from models import ScheduledMatch


NOISY_LOGGERS = [
    "response_generator",
    "query_manager",
    "httpx",
    "httpcore",
    "openai",
]


def build_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("retry_missing_matches")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    for logger_name in NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    return logger


def parse_query_ids(raw_value: str) -> Optional[List[int]]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None
    values: List[int] = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    return values or None


def resolve_path(path_value: str) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (ROOT_DIR / candidate).resolve()


def build_expected_pairs(model_names: Sequence[str]) -> List[Tuple[str, str]]:
    return list(combinations(model_names, 2))


def load_existing_pairs(db_manager: DatabaseManager) -> Dict[int, set]:
    rows = db_manager.execute_query(
        """
        SELECT query_id, model_a, model_b
        FROM matches
        """
    )
    existing: Dict[int, set] = {}
    for row in rows:
        query_id = int(row["query_id"])
        existing.setdefault(query_id, set()).add((str(row["model_a"]), str(row["model_b"])))
    return existing


def detect_missing_matches(
    query_ids: Sequence[int],
    expected_pairs: Sequence[Tuple[str, str]],
    existing_pairs: Dict[int, set],
) -> List[Tuple[int, str, str]]:
    missing: List[Tuple[int, str, str]] = []
    for query_id in query_ids:
        seen = existing_pairs.get(query_id, set())
        for model_a, model_b in expected_pairs:
            if (model_a, model_b) not in seen:
                missing.append((query_id, model_a, model_b))
    return missing


def find_incomplete_query_ids(
    all_query_ids: Sequence[int],
    expected_pairs: Sequence[Tuple[str, str]],
    existing_pairs: Dict[int, set],
) -> List[int]:
    expected_count = len(expected_pairs)
    incomplete: List[int] = []
    for query_id in all_query_ids:
        if len(existing_pairs.get(query_id, set())) < expected_count:
            incomplete.append(query_id)
    return incomplete


def save_summary(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def format_retry_result(result) -> str:
    if result.final_winner == "A":
        winner = result.model_a
    elif result.final_winner == "B":
        winner = result.model_b
    else:
        winner = "TIE"

    return (
        f"Retry result | query={result.query_id} | {result.model_a} vs {result.model_b} "
        f"| winner={winner} | confidence={result.final_confidence:.3f} "
        f"| prob={result.final_preference_prob:.3f} | mle={result.used_for_mle} "
        f"| reason={result.decision_reason}"
    )


def run_retry(args) -> None:
    db_path = resolve_path(args.db_path)
    log_path = resolve_path(args.log)
    summary_path = resolve_path(args.summary)
    logger = build_logger(log_path)

    evaluator = V2Evaluator(
        db_path=str(db_path),
        query_file="data/queries/benchmark_all_annotated.jsonl",
        models_config={},
        use_bidirectional=True,
    )

    model_names = evaluator.list_available_models()
    evaluator.initialize_models(model_names)
    queries = evaluator._load_annotated_queries("data/queries/benchmark_all_annotated.jsonl")
    query_lookup = {query.query_id: query for query in queries}
    all_query_ids = sorted(query_lookup.keys())

    expected_pairs = build_expected_pairs(model_names)
    db_manager = DatabaseManager(str(db_path))
    existing_pairs = load_existing_pairs(db_manager)

    requested_query_ids = parse_query_ids(args.query_ids)
    if requested_query_ids is None:
        target_query_ids = find_incomplete_query_ids(all_query_ids, expected_pairs, existing_pairs)
    else:
        target_query_ids = requested_query_ids

    missing_before = detect_missing_matches(target_query_ids, expected_pairs, existing_pairs)

    logger.info("Retry missing matches started")
    logger.info("DB: %s", db_path)
    logger.info("Enabled evaluation models: %s", ", ".join(model_names))
    logger.info("Target queries: %s", ",".join(str(item) for item in target_query_ids) if target_query_ids else "(none)")
    logger.info("Missing battles before retry: %s", len(missing_before))

    summary = {
        "started_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "db_path": str(db_path),
        "models": model_names,
        "target_query_ids": target_query_ids,
        "missing_before": [
            {"query_id": query_id, "model_a": model_a, "model_b": model_b}
            for query_id, model_a, model_b in missing_before
        ],
        "attempted": 0,
        "succeeded": 0,
        "failed": 0,
        "failures": [],
    }
    save_summary(summary_path, summary)

    if not missing_before:
        logger.info("No missing battles detected")
        return

    try:
        for query_id, model_a, model_b in missing_before:
            summary["updated_at"] = datetime.now().isoformat()
            summary["attempted"] += 1
            save_summary(summary_path, summary)

            current_existing_pairs = load_existing_pairs(db_manager).get(query_id, set())
            if (model_a, model_b) in current_existing_pairs:
                logger.info(
                    "Skip existing retry target | query=%s | %s vs %s",
                    query_id,
                    model_a,
                    model_b,
                )
                continue

            query = query_lookup.get(query_id)
            if query is None:
                summary["failed"] += 1
                summary["failures"].append(
                    {
                        "query_id": query_id,
                        "model_a": model_a,
                        "model_b": model_b,
                        "reason": "query_not_found",
                    }
                )
                logger.error("Retry failed | query=%s | %s vs %s | query_not_found", query_id, model_a, model_b)
                save_summary(summary_path, summary)
                continue

            scheduled_match = ScheduledMatch(
                match_id=f"smoke-{query_id}-{model_a}-vs-{model_b}",
                model_a=model_a,
                model_b=model_b,
                query=query,
                sampled_dimension=(
                    "semantic_coherence"
                    if "semantic_coherence" in query.capability_mask
                    else query.capability_mask[0]
                ),
                priority_score=1.0,
            )
            result = evaluator.match_executor.execute_match(scheduled_match)
            if result is None:
                summary["failed"] += 1
                summary["failures"].append(
                    {
                        "query_id": query_id,
                        "model_a": model_a,
                        "model_b": model_b,
                        "reason": "execute_match_returned_none",
                    }
                )
                logger.warning("Retry failed | query=%s | %s vs %s", query_id, model_a, model_b)
                save_summary(summary_path, summary)
                continue

            summary["succeeded"] += 1
            logger.info(format_retry_result(result))
            save_summary(summary_path, summary)
    except KeyboardInterrupt:
        logger.warning("Retry interrupted by user")

    existing_after = load_existing_pairs(db_manager)
    missing_after = detect_missing_matches(target_query_ids, expected_pairs, existing_after)
    summary["updated_at"] = datetime.now().isoformat()
    summary["finished_at"] = datetime.now().isoformat()
    summary["missing_after"] = [
        {"query_id": query_id, "model_a": model_a, "model_b": model_b}
        for query_id, model_a, model_b in missing_after
    ]
    save_summary(summary_path, summary)

    logger.info(
        "Retry finished | attempted=%s | succeeded=%s | failed=%s | remaining_missing=%s",
        summary["attempted"],
        summary["succeeded"],
        summary["failed"],
        len(missing_after),
    )

    if not args.solve:
        return

    match_storage = MatchStorage(db_manager)
    dimensions = _collect_all_dimensions(db_manager)
    if not dimensions:
        logger.warning("No dimensions available for solve")
        return

    leaderboard_output = resolve_path(args.leaderboard_output)
    _dump_leaderboards(db_manager, match_storage, leaderboard_output, dimensions)
    logger.info("Leaderboards updated -> %s", leaderboard_output)

    if args.domain_leaderboard_output:
        domain_output = resolve_path(args.domain_leaderboard_output)
        _dump_domain_leaderboards(db_manager, match_storage, domain_output, dimensions)
        logger.info("Domain leaderboards updated -> %s", domain_output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retry only the missing battles in an existing PairRank-Bench v2 DB")
    parser.add_argument(
        "--db-path",
        default="data/database/pairrank_full_eval_clean.db",
        help="SQLite database path",
    )
    parser.add_argument(
        "--query-ids",
        default="",
        help="Optional comma-separated query ids to retry; default is all incomplete queries",
    )
    parser.add_argument(
        "--log",
        default="logs/retry_missing_matches.log",
        help="Retry log path",
    )
    parser.add_argument(
        "--summary",
        default="data/retry_missing_matches_summary.json",
        help="Summary json path",
    )
    parser.add_argument(
        "--solve",
        action="store_true",
        help="Regenerate leaderboards after retrying missing battles",
    )
    parser.add_argument(
        "--leaderboard-output",
        default="data/manual_review/manual_review_leaderboards.json",
        help="Leaderboard output path when --solve is used",
    )
    parser.add_argument(
        "--domain-leaderboard-output",
        default="data/manual_review/manual_review_domain_leaderboards.json",
        help="Domain leaderboard output path when --solve is used",
    )
    args = parser.parse_args()

    os.makedirs(resolve_path(args.log).parent, exist_ok=True)
    os.makedirs(resolve_path(args.summary).parent, exist_ok=True)
    run_retry(args)


if __name__ == "__main__":
    main()
