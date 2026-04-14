"""
Pre-generate model responses for all benchmark queries.

Features:
- stores responses under data/responses/by_query/query_0001/<model>.json
- mirrors legacy cache files for compatibility
- safe to interrupt with Ctrl+C
- reruns automatically skip completed response files and continue
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from model_registry import ModelRegistry
from query_manager import QueryManager
from response_generator import ResponseGenerator


def build_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("pregenerate_responses")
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


def parse_model_names(raw_value: str) -> Optional[List[str]]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def ensure_parent(path_value: Path) -> None:
    path_value.parent.mkdir(parents=True, exist_ok=True)


def save_progress(progress_path: Path, payload: Dict) -> None:
    ensure_parent(progress_path)
    progress_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def compute_existing_progress(
    generators: Dict[str, ResponseGenerator],
    model_names: List[str],
    queries,
) -> Tuple[int, Optional[Tuple[int, str]]]:
    completed = 0
    first_missing: Optional[Tuple[int, str]] = None
    for query in queries:
        for model_name in model_names:
            if generators[model_name].load_response(model_name, query.query_id) is not None:
                completed += 1
            elif first_missing is None:
                first_missing = (query.query_id, model_name)
    return completed, first_missing


def run_pregeneration(
    query_file: str,
    models: Optional[List[str]],
    benchmark_source_path: Optional[str],
    progress_path: Path,
    log_path: Path,
    limit: Optional[int],
    overwrite: bool,
) -> None:
    logger = build_logger(log_path)
    resolved_benchmark_source_path = None
    if benchmark_source_path:
        benchmark_candidate = Path(benchmark_source_path)
        resolved_benchmark_source_path = str(
            benchmark_candidate if benchmark_candidate.is_absolute() else (ROOT_DIR / benchmark_candidate).resolve()
        )

    models_config = load_yaml_config(str(ROOT_DIR / "config" / "models.yaml"))
    model_registry = ModelRegistry(models_config)
    model_names = models or model_registry.get_model_names()
    if not model_names:
        raise RuntimeError("No enabled evaluation models found")

    query_manager = QueryManager(
        taxonomy_config_path=str(ROOT_DIR / "config" / "capability_taxonomy.yaml"),
        benchmark_source_path=resolved_benchmark_source_path,
    )
    queries = query_manager.load_queries(
        str((ROOT_DIR / query_file).resolve()) if not Path(query_file).is_absolute() else query_file,
        benchmark_source_path=resolved_benchmark_source_path,
    )
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        raise RuntimeError("No queries loaded for pregeneration")

    generators: Dict[str, ResponseGenerator] = {}
    for model_name in model_names:
        model_config = model_registry.get_model_config(model_name)
        if model_config is None:
            raise ValueError(f"Model {model_name} is missing from config/models.yaml")
        ResponseGenerator.validate_model_config(model_config)
        generators[model_name] = ResponseGenerator(model_config, model_registry.generation_config)

    total_expected = len(queries) * len(model_names)
    existing_count, first_missing = compute_existing_progress(generators, model_names, queries)
    logger.info("Pregeneration started")
    logger.info("Queries: %s | Models: %s | Expected files: %s", len(queries), ", ".join(model_names), total_expected)
    logger.info("Existing cached responses before run: %s", existing_count)
    if first_missing is not None:
        logger.info("Resume point detected at query_id=%s model=%s", first_missing[0], first_missing[1])
    else:
        logger.info("All target responses already exist")

    state = {
        "started_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "status": "running",
        "query_file": query_file,
        "benchmark_source_path": resolved_benchmark_source_path,
        "models": model_names,
        "query_count": len(queries),
        "total_expected": total_expected,
        "completed_existing_before_run": existing_count,
        "completed_after_run": existing_count,
        "generated_this_run": 0,
        "skipped_this_run": 0,
        "failed_this_run": 0,
        "last_completed_query_id": None,
        "last_completed_model": None,
        "current_query_id": None,
        "current_model": None,
        "first_missing_before_run": (
            {"query_id": first_missing[0], "model": first_missing[1]}
            if first_missing is not None
            else None
        ),
        "failures": [],
    }
    save_progress(progress_path, state)

    try:
        for query_index, query in enumerate(queries, start=1):
            for model_index, model_name in enumerate(model_names, start=1):
                state["current_query_id"] = query.query_id
                state["current_model"] = model_name

                existing_before = generators[model_name].load_response(model_name, query.query_id) is not None
                if existing_before and not overwrite:
                    state["skipped_this_run"] += 1
                    state["last_completed_query_id"] = query.query_id
                    state["last_completed_model"] = model_name
                    state["updated_at"] = datetime.now().isoformat()
                    save_progress(progress_path, state)
                    logger.info(
                        "Skip existing [%s/%s | %s/%s]: query_id=%s model=%s",
                        query_index,
                        len(queries),
                        model_index,
                        len(model_names),
                        query.query_id,
                        model_name,
                    )
                    continue

                logger.info(
                    "Generate [%s/%s | %s/%s]: query_id=%s model=%s",
                    query_index,
                    len(queries),
                    model_index,
                    len(model_names),
                    query.query_id,
                    model_name,
                )
                response = generators[model_name].generate(
                    query=query.text,
                    model_name=model_name,
                    query_id=query.query_id,
                    use_cache=not overwrite,
                )
                if response is None:
                    state["failed_this_run"] += 1
                    state["failures"].append(
                        {
                            "query_id": query.query_id,
                            "model": model_name,
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                    state["updated_at"] = datetime.now().isoformat()
                    save_progress(progress_path, state)
                    logger.error("Generation failed: query_id=%s model=%s", query.query_id, model_name)
                    continue

                generators[model_name].save_response(response, model_name)
                state["generated_this_run"] += 1
                if not existing_before:
                    state["completed_after_run"] += 1
                state["last_completed_query_id"] = query.query_id
                state["last_completed_model"] = model_name
                state["updated_at"] = datetime.now().isoformat()
                save_progress(progress_path, state)

    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["updated_at"] = datetime.now().isoformat()
        save_progress(progress_path, state)
        logger.warning("Pregeneration interrupted by user at query_id=%s model=%s", state["current_query_id"], state["current_model"])
        return

    state["status"] = "completed"
    state["updated_at"] = datetime.now().isoformat()
    save_progress(progress_path, state)
    logger.info(
        "Pregeneration finished: generated=%s skipped=%s failed=%s completed=%s/%s",
        state["generated_this_run"],
        state["skipped_this_run"],
        state["failed_this_run"],
        state["completed_after_run"],
        total_expected,
    )
    logger.info("Progress manifest written to %s", progress_path)


def main():
    parser = argparse.ArgumentParser(description="Pre-generate cached responses for all benchmark queries")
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
        help="Comma-separated model names. Defaults to all enabled evaluation models.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional query limit for a smaller trial run",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate responses even if cache files already exist",
    )
    parser.add_argument(
        "--progress",
        default="data/responses/precompute_progress.json",
        help="Progress manifest path relative to pairrank-bench/",
    )
    parser.add_argument(
        "--log",
        default="logs/pregenerate_responses.log",
        help="Log file path relative to pairrank-bench/",
    )
    args = parser.parse_args()

    benchmark_source_path = args.benchmark_source_path or None
    models = parse_model_names(args.models)
    progress_path = ROOT_DIR / args.progress
    log_path = ROOT_DIR / args.log

    os.makedirs(progress_path.parent, exist_ok=True)
    os.makedirs(log_path.parent, exist_ok=True)

    run_pregeneration(
        query_file=args.query_file,
        models=models,
        benchmark_source_path=benchmark_source_path,
        progress_path=progress_path,
        log_path=log_path,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
