"""
Fill only the missing cached responses for selected evaluation models.

Features:
- scans both canonical and legacy cache layouts
- only generates missing responses
- safe to interrupt with Ctrl+C
- reruns automatically continue from remaining missing items
- supports restricting to specific models or query ids
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from model_registry import ModelRegistry
from query_manager import QueryManager
from response_generator import ResponseGenerator


def build_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("fill_missing_responses")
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
    return logger


def parse_csv(raw_value: str) -> Optional[List[str]]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def parse_query_ids(raw_value: str) -> Optional[List[int]]:
    items = parse_csv(raw_value)
    if not items:
        return None
    query_ids: List[int] = []
    for item in items:
        query_ids.append(int(item))
    return query_ids


def save_progress(progress_path: Path, payload: Dict) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def resolve_query_file(query_file: str) -> str:
    candidate = Path(query_file)
    if candidate.is_absolute():
        return str(candidate)
    return str((ROOT_DIR / candidate).resolve())


def resolve_optional_path(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None
    candidate = Path(path_value)
    if candidate.is_absolute():
        return str(candidate)
    return str((ROOT_DIR / candidate).resolve())


def load_generators(
    model_registry: ModelRegistry,
    model_names: Sequence[str],
) -> Dict[str, ResponseGenerator]:
    generators: Dict[str, ResponseGenerator] = {}
    for model_name in model_names:
        model_config = model_registry.get_model_config(model_name)
        if model_config is None:
            raise ValueError(f"Model {model_name} is missing from config/models.yaml")
        ResponseGenerator.validate_model_config(model_config)
        generators[model_name] = ResponseGenerator(model_config, model_registry.generation_config)
    return generators


def detect_missing_items(
    generators: Dict[str, ResponseGenerator],
    model_names: Sequence[str],
    queries,
    selected_query_ids: Optional[Sequence[int]] = None,
) -> Tuple[List[Tuple[int, str]], Dict[str, List[int]]]:
    selected_query_id_set = set(selected_query_ids) if selected_query_ids is not None else None
    missing_items: List[Tuple[int, str]] = []
    missing_by_model: Dict[str, List[int]] = {model_name: [] for model_name in model_names}

    for query in queries:
        if selected_query_id_set is not None and query.query_id not in selected_query_id_set:
            continue
        for model_name in model_names:
            if generators[model_name].load_response(model_name, query.query_id) is None:
                missing_items.append((query.query_id, model_name))
                missing_by_model[model_name].append(query.query_id)
    return missing_items, missing_by_model


def run_fill_missing(
    query_file: str,
    models: Optional[List[str]],
    benchmark_source_path: Optional[str],
    progress_path: Path,
    log_path: Path,
    query_ids: Optional[List[int]],
    include_disabled: bool,
    dry_run: bool,
) -> None:
    logger = build_logger(log_path)

    models_config = load_yaml_config(str(ROOT_DIR / "config" / "models.yaml"))
    model_registry = ModelRegistry(models_config)
    if models:
        model_names = models
    else:
        model_names = model_registry.get_model_names(enabled_only=not include_disabled)

    if not model_names:
        raise RuntimeError("No target models resolved")

    query_manager = QueryManager(
        taxonomy_config_path=str(ROOT_DIR / "config" / "capability_taxonomy.yaml"),
        benchmark_source_path=resolve_optional_path(benchmark_source_path),
    )
    queries = query_manager.load_queries(
        resolve_query_file(query_file),
        benchmark_source_path=resolve_optional_path(benchmark_source_path),
    )
    if not queries:
        raise RuntimeError("No queries loaded")

    generators = load_generators(model_registry, model_names)
    missing_items, missing_by_model = detect_missing_items(
        generators=generators,
        model_names=model_names,
        queries=queries,
        selected_query_ids=query_ids,
    )

    logger.info("Missing-response fill started")
    logger.info("Target models: %s", ", ".join(model_names))
    logger.info("Total missing items: %s", len(missing_items))
    for model_name in model_names:
        logger.info("Missing for %s: %s", model_name, len(missing_by_model.get(model_name, [])))

    state = {
        "started_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "status": "dry_run" if dry_run else "running",
        "query_file": query_file,
        "benchmark_source_path": resolve_optional_path(benchmark_source_path),
        "models": model_names,
        "query_ids_filter": query_ids,
        "missing_total": len(missing_items),
        "missing_by_model": missing_by_model,
        "generated_this_run": 0,
        "failed_this_run": 0,
        "last_completed_query_id": None,
        "last_completed_model": None,
        "current_query_id": None,
        "current_model": None,
        "failures": [],
    }
    save_progress(progress_path, state)

    if dry_run:
        logger.info("Dry run only; no responses were generated")
        return

    query_lookup = {query.query_id: query for query in queries}

    try:
        for index, (query_id, model_name) in enumerate(missing_items, start=1):
            query = query_lookup.get(query_id)
            if query is None:
                state["failed_this_run"] += 1
                state["failures"].append(
                    {
                        "query_id": query_id,
                        "model": model_name,
                        "timestamp": datetime.now().isoformat(),
                        "reason": "query_not_found",
                    }
                )
                continue

            state["current_query_id"] = query_id
            state["current_model"] = model_name
            state["updated_at"] = datetime.now().isoformat()
            save_progress(progress_path, state)

            logger.info(
                "Generate missing [%s/%s]: query_id=%s model=%s",
                index,
                len(missing_items),
                query_id,
                model_name,
            )
            response = generators[model_name].generate(
                query=query.text,
                model_name=model_name,
                query_id=query_id,
                use_cache=True,
            )
            if response is None:
                state["failed_this_run"] += 1
                state["failures"].append(
                    {
                        "query_id": query_id,
                        "model": model_name,
                        "timestamp": datetime.now().isoformat(),
                        "reason": "generation_failed",
                    }
                )
                state["updated_at"] = datetime.now().isoformat()
                save_progress(progress_path, state)
                logger.error("Generation failed: query_id=%s model=%s", query_id, model_name)
                continue

            generators[model_name].save_response(response, model_name)
            state["generated_this_run"] += 1
            state["last_completed_query_id"] = query_id
            state["last_completed_model"] = model_name
            state["updated_at"] = datetime.now().isoformat()
            save_progress(progress_path, state)

    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["updated_at"] = datetime.now().isoformat()
        save_progress(progress_path, state)
        logger.warning(
            "Missing-response fill interrupted by user at query_id=%s model=%s",
            state["current_query_id"],
            state["current_model"],
        )
        return

    remaining_items, remaining_by_model = detect_missing_items(
        generators=generators,
        model_names=model_names,
        queries=queries,
        selected_query_ids=query_ids,
    )
    state["status"] = "completed"
    state["updated_at"] = datetime.now().isoformat()
    state["remaining_total"] = len(remaining_items)
    state["remaining_by_model"] = remaining_by_model
    save_progress(progress_path, state)
    logger.info(
        "Missing-response fill finished: generated=%s failed=%s remaining=%s",
        state["generated_this_run"],
        state["failed_this_run"],
        len(remaining_items),
    )
    logger.info("Progress manifest written to %s", progress_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill only the missing cached responses")
    parser.add_argument(
        "--query-file",
        default="data/queries/benchmark_all_annotated.jsonl",
        help="Annotated query file relative to pairrank-bench/",
    )
    parser.add_argument(
        "--benchmark-source-path",
        default="",
        help="Optional raw benchmark file path used to enrich annotated queries",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. Defaults to enabled evaluation models.",
    )
    parser.add_argument(
        "--query-ids",
        default="",
        help="Optional comma-separated query ids to limit filling scope.",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="When no --models is provided, include disabled evaluation models too.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only detect and report missing responses without generating them.",
    )
    parser.add_argument(
        "--progress",
        default="data/responses/fill_missing_progress.json",
        help="Progress manifest path relative to pairrank-bench/",
    )
    parser.add_argument(
        "--log",
        default="logs/fill_missing_responses.log",
        help="Log file path relative to pairrank-bench/",
    )
    args = parser.parse_args()

    progress_path = ROOT_DIR / args.progress
    log_path = ROOT_DIR / args.log
    os.makedirs(progress_path.parent, exist_ok=True)
    os.makedirs(log_path.parent, exist_ok=True)

    run_fill_missing(
        query_file=args.query_file,
        models=parse_csv(args.models),
        benchmark_source_path=args.benchmark_source_path or None,
        progress_path=progress_path,
        log_path=log_path,
        query_ids=parse_query_ids(args.query_ids),
        include_disabled=args.include_disabled,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
