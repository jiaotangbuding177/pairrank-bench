"""
Manual review workflow for PairRank-Bench v2.

Features:
- backfill historical tie matches into a dedicated manual review queue
- export pending review cases to JSONL for human annotation
- import human decisions and write them back into match history
- optionally re-solve MLE leaderboards after import
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, List

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database_manager import DatabaseManager
from init_db import init_database
from leaderboard_generator import LeaderboardGenerator
from match_storage import MatchStorage
from mle_engine import MLEEngine


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("manual_review_workflow")


def _resolve_path(path_value: str) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (ROOT_DIR / candidate).resolve()


def _write_jsonl(path: Path, rows: Iterable[Dict]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _load_review_payloads(path: Path) -> List[Dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("JSON file must contain a list of review items")
        return payload

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc}") from exc
    return rows


def _collect_all_dimensions(db_manager: DatabaseManager) -> List[str]:
    rows = db_manager.execute_query(
        "SELECT DISTINCT dimension FROM dimension_match_records ORDER BY dimension ASC"
    )
    return [row["dimension"] for row in rows]


def _serialize_leaderboard(leaderboard) -> List[Dict]:
    return [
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


def _dump_leaderboards(db_manager: DatabaseManager, match_storage: MatchStorage, output_path: Path, dimensions: List[str]) -> None:
    mle_engine = MLEEngine(db_manager, match_storage)
    generator = LeaderboardGenerator(mle_engine)
    payload = {}
    for dimension in dimensions:
        leaderboard = generator.generate_capability_leaderboard(
            capability=dimension,
            force_resolve=True,
        )
        payload[dimension] = _serialize_leaderboard(leaderboard)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _dump_domain_leaderboards(
    db_manager: DatabaseManager,
    match_storage: MatchStorage,
    output_path: Path,
    dimensions: List[str],
) -> None:
    mle_engine = MLEEngine(db_manager, match_storage)
    generator = LeaderboardGenerator(mle_engine)
    usable_query_ids = set(match_storage.get_query_ids_with_usable_mle_records())
    group_sources = {
        "domain_tags": match_storage.get_query_ids_grouped_by_domain(),
        "domain1": match_storage.get_query_ids_grouped_by_domain1(),
        "domain2": match_storage.get_query_ids_grouped_by_domain2(),
    }
    payload: Dict[str, Dict] = {}

    for group_name, grouped_query_ids in group_sources.items():
        group_payload: Dict[str, Dict] = {}
        for label in sorted(grouped_query_ids.keys()):
            query_ids = grouped_query_ids[label]
            usable_ids = [query_id for query_id in query_ids if query_id in usable_query_ids]
            overall_records = match_storage.get_dimension_records(
                only_mle=True,
                query_ids=query_ids,
            )

            label_payload = {
                "query_count": len(query_ids),
                "usable_query_count": len(usable_ids),
                "record_count": len(overall_records),
                "has_data": bool(overall_records),
                "overall": [],
                "by_dimension": {},
            }

            if overall_records:
                label_payload["overall"] = _serialize_leaderboard(
                    generator.generate_filtered_leaderboard(
                        capability=f"{group_name}::{label}::overall",
                        match_records=overall_records,
                    )
                )

            for dimension in dimensions:
                filtered_records = match_storage.get_dimension_records(
                    dimension=dimension,
                    only_mle=True,
                    query_ids=query_ids,
                )
                label_payload["by_dimension"][dimension] = {
                    "record_count": len(filtered_records),
                    "entries": [],
                }
                if not filtered_records:
                    continue
                label_payload["by_dimension"][dimension]["entries"] = _serialize_leaderboard(
                    generator.generate_filtered_leaderboard(
                        capability=f"{group_name}::{label}::{dimension}",
                        match_records=filtered_records,
                    )
                )

            group_payload[label] = label_payload

        payload[group_name] = group_payload

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def export_pending_reviews(args) -> None:
    db_path = _resolve_path(args.db_path)
    init_database(str(db_path), force=False)
    output_path = _resolve_path(args.output)
    db_manager = DatabaseManager(str(db_path))
    match_storage = MatchStorage(db_manager)

    backfilled = match_storage.backfill_manual_review_queue()
    items = match_storage.get_manual_review_items(
        status=args.status,
        limit=args.limit,
    )
    rows = [
        {
            "match_id": item["match_id"],
            "query_id": item["query_id"],
            "sampled_dimension": item["sampled_dimension"],
            "active_dimensions": item["active_dimensions"],
            "model_a": item["model_a"],
            "model_b": item["model_b"],
            "query_text": item["query_text"],
            "response_a_text": item["response_a_text"],
            "response_b_text": item["response_b_text"],
            "response_a_path": item.get("response_a_path", ""),
            "response_b_path": item.get("response_b_path", ""),
            "original_outcome": item["original_outcome"],
            "original_decision_reason": item["original_decision_reason"],
            "manual_winner": item.get("manual_winner") or "",
            "manual_confidence": item.get("manual_confidence", 1.0),
            "manual_reason": item.get("manual_reason") or "",
            "reviewer_id": item.get("reviewer_id") or "",
        }
        for item in items
    ]
    exported = _write_jsonl(output_path, rows)

    logger.info("Backfilled historical ties: %s", backfilled)
    logger.info("Exported review cases: %s -> %s", exported, output_path)


def import_review_results(args) -> None:
    db_path = _resolve_path(args.db_path)
    init_database(str(db_path), force=False)
    input_path = _resolve_path(args.input)
    db_manager = DatabaseManager(str(db_path))
    match_storage = MatchStorage(db_manager)

    payloads = _load_review_payloads(input_path)
    if not payloads:
        logger.warning("No review items found in %s", input_path)
        return

    affected_dimensions = set()
    applied = 0
    skipped = 0

    for item in payloads:
        manual_winner = (
            item.get("manual_winner")
            or item.get("winner")
            or item.get("final_winner")
            or ""
        )
        if not item.get("match_id") or not str(manual_winner).strip():
            skipped += 1
            continue

        dimensions = match_storage.apply_manual_review(
            match_id=str(item["match_id"]),
            manual_winner=str(manual_winner),
            reviewer_id=str(item.get("reviewer_id") or ""),
            manual_confidence=(
                None if item.get("manual_confidence") in {"", None}
                else float(item.get("manual_confidence"))
            ),
            manual_reason=str(item.get("manual_reason") or item.get("reason") or ""),
            imported_from=str(input_path),
        )
        affected_dimensions.update(dimensions)
        applied += 1

    logger.info("Imported manual review results: applied=%s skipped=%s", applied, skipped)

    if not args.solve:
        return

    dimensions = sorted(affected_dimensions) if affected_dimensions else _collect_all_dimensions(db_manager)
    if not dimensions:
        logger.warning("No dimensions available for solving after manual import")
        return

    leaderboard_output = _resolve_path(args.leaderboard_output)
    _dump_leaderboards(db_manager, match_storage, leaderboard_output, dimensions)
    logger.info("Leaderboards updated for %s dimensions -> %s", len(dimensions), leaderboard_output)

    if args.domain_leaderboard_output:
        domain_output = _resolve_path(args.domain_leaderboard_output)
        _dump_domain_leaderboards(db_manager, match_storage, domain_output, dimensions)
        logger.info("Domain leaderboards updated -> %s", domain_output)


def solve_leaderboards(args) -> None:
    db_path = _resolve_path(args.db_path)
    init_database(str(db_path), force=False)
    db_manager = DatabaseManager(str(db_path))
    match_storage = MatchStorage(db_manager)

    dimensions = _collect_all_dimensions(db_manager)
    if not dimensions:
        logger.warning("No dimensions available for solving")
        return

    leaderboard_output = _resolve_path(args.leaderboard_output)
    _dump_leaderboards(db_manager, match_storage, leaderboard_output, dimensions)
    logger.info("Leaderboards updated for %s dimensions -> %s", len(dimensions), leaderboard_output)

    if args.domain_leaderboard_output:
        domain_output = _resolve_path(args.domain_leaderboard_output)
        _dump_domain_leaderboards(db_manager, match_storage, domain_output, dimensions)
        logger.info("Domain leaderboards updated -> %s", domain_output)


def main():
    parser = argparse.ArgumentParser(description="Manual review workflow for PairRank-Bench v2")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Export pending tie cases for manual review")
    export_parser.add_argument(
        "--db-path",
        default="data/database/pairrank_position_v2.db",
        help="SQLite database path",
    )
    export_parser.add_argument(
        "--output",
        default="data/manual_review/pending_tie_reviews.jsonl",
        help="JSONL file to write pending review cases",
    )
    export_parser.add_argument(
        "--status",
        default="pending",
        help="Queue status to export, e.g. pending or resolved",
    )
    export_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit",
    )
    export_parser.set_defaults(func=export_pending_reviews)

    import_parser = subparsers.add_parser("import", help="Import human review results and solve leaderboards")
    import_parser.add_argument(
        "--db-path",
        default="data/database/pairrank_position_v2.db",
        help="SQLite database path",
    )
    import_parser.add_argument(
        "--input",
        required=True,
        help="JSONL or JSON file containing manual review decisions",
    )
    import_parser.add_argument(
        "--solve",
        action="store_true",
        help="Re-solve leaderboards after importing human decisions",
    )
    import_parser.add_argument(
        "--leaderboard-output",
        default="data/manual_review/manual_review_leaderboards.json",
        help="Path to save refreshed leaderboard json when --solve is used",
    )
    import_parser.add_argument(
        "--domain-leaderboard-output",
        default="data/manual_review/manual_review_domain_leaderboards.json",
        help="Optional path to save domain-scoped leaderboard json when --solve is used",
    )
    import_parser.set_defaults(func=import_review_results)

    solve_parser = subparsers.add_parser("solve", help="Solve leaderboards directly from the existing database")
    solve_parser.add_argument(
        "--db-path",
        default="data/database/pairrank_position_v2.db",
        help="SQLite database path",
    )
    solve_parser.add_argument(
        "--leaderboard-output",
        default="data/manual_review/manual_review_leaderboards.json",
        help="Path to save refreshed leaderboard json",
    )
    solve_parser.add_argument(
        "--domain-leaderboard-output",
        default="data/manual_review/manual_review_domain_leaderboards.json",
        help="Optional path to save domain-scoped leaderboard json",
    )
    solve_parser.set_defaults(func=solve_leaderboards)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
