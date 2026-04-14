"""
Replay a real failed smoke-test match with the local critic.

This script:
1. finds a real match from `data/smoke_test_results.json`
2. restores the original query by `query_id`
3. loads cached model responses from `data/responses/<model>/<query_id>.jsonl`
4. optionally regenerates missing responses and saves them
5. reruns bidirectional critic judging for multiple rounds
6. saves per-attempt raw critic outputs for failure analysis
"""
import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from critic_evaluator import CriticEvaluator
from model_registry import ModelRegistry
from models import PairwiseJudgment
from query_manager import QueryManager
from response_generator import ResponseGenerator


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("real_failed_match_repro")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def resolve_model_reference(model_reference: str) -> str:
    candidate = Path(model_reference)
    if candidate.is_absolute():
        return str(candidate)
    if candidate.exists():
        return str(candidate.resolve())

    resolved_local = ROOT_DIR / candidate
    if resolved_local.exists():
        return str(resolved_local.resolve())

    return model_reference


def load_critic() -> CriticEvaluator:
    critic_config = load_yaml_config(str(ROOT_DIR / "config" / "critic.yaml"))
    critic_section = critic_config.get("critic", {})
    model_reference = (
        critic_section.get("model_path")
        or critic_section.get("hf_repo_id")
        or critic_section.get("source_url")
        or ""
    )
    if not model_reference:
        raise ValueError("critic model reference is empty")

    return CriticEvaluator(
        critic_model_path=resolve_model_reference(model_reference),
        use_transformers=critic_section.get("backend", "transformers") == "transformers",
        runtime_config=critic_section,
    )


def load_model_registry() -> ModelRegistry:
    return ModelRegistry(load_yaml_config(str(ROOT_DIR / "config" / "models.yaml")))


def load_query_manager() -> QueryManager:
    manager = QueryManager(
        taxonomy_config_path=str(ROOT_DIR / "config" / "capability_taxonomy.yaml"),
        benchmark_source_path=str(ROOT_DIR.parent / "WritingBench-main" / "benchmark_query" / "benchmark_all.jsonl"),
    )
    manager.load_queries(
        str(ROOT_DIR / "data" / "queries" / "benchmark_all_annotated.jsonl"),
        benchmark_source_path=str(ROOT_DIR.parent / "WritingBench-main" / "benchmark_query" / "benchmark_all.jsonl"),
    )
    return manager


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_smoke_match(results_path: Path, match_id: str = "", query_id: Optional[int] = None) -> Dict[str, Any]:
    payload = read_json(results_path)
    matches = payload.get("matches", [])
    if not matches:
        raise ValueError(f"no matches found in {results_path}")

    if match_id:
        for match in matches:
            if match.get("match_id") == match_id:
                return match
        raise ValueError(f"match_id not found in {results_path}: {match_id}")

    if query_id is not None:
        for match in matches:
            if int(match.get("query_id", -1)) == query_id and not bool(match.get("is_consistent", True)):
                return match

    for match in matches:
        if not bool(match.get("is_consistent", True)):
            return match

    return matches[0]


def load_cached_response(model_name: str, query_id: int) -> Optional[Dict[str, Any]]:
    path = ROOT_DIR / "data" / "responses" / model_name / f"{query_id}.jsonl"
    if not path.exists():
        return None
    line = path.read_text(encoding="utf-8").splitlines()[0].strip()
    return json.loads(line) if line else None


def ensure_response_text(
    registry: ModelRegistry,
    model_name: str,
    query_id: int,
    query_text: str,
    regenerate_missing: bool,
    logger: logging.Logger,
) -> Dict[str, Any]:
    cached = load_cached_response(model_name, query_id)
    if cached and cached.get("content"):
        return {
            "source": "cache",
            "content": cached["content"],
            "metadata": cached,
        }

    if not regenerate_missing:
        raise FileNotFoundError(
            f"missing cached response for model={model_name}, query_id={query_id}. "
            "Rerun the smoke test after enabling response caching, or use --regenerate-missing-responses."
        )

    config = registry.get_model_config(model_name)
    if config is None:
        raise ValueError(f"model config not found: {model_name}")
    ResponseGenerator.validate_model_config(config)
    generator = ResponseGenerator(config, registry.generation_config)
    response = generator.generate(query=query_text, model_name=model_name, query_id=query_id)
    if response is None:
        raise RuntimeError(f"failed to regenerate response for {model_name} @ query {query_id}")
    generator.save_response(response, model_name)
    logger.info("Regenerated and cached response for %s @ query %s", model_name, query_id)
    return {
        "source": "generated",
        "content": response.content,
        "metadata": {
            "model_name": response.model_name,
            "query_id": response.query_id,
            "generation_time": response.generation_time,
            "timestamp": response.timestamp.isoformat(),
            "generation_config": response.generation_config,
        },
    }


def judgment_to_dict(judgment: Any) -> Optional[Dict[str, Any]]:
    if judgment is None:
        return None
    return {
        "winner": judgment.winner,
        "confidence": judgment.confidence,
        "preference_prob": judgment.preference_prob,
        "score_a": judgment.score_a,
        "score_b": judgment.score_b,
        "reasoning": judgment.reasoning,
        "tie_type": judgment.tie_type,
        "insufficient_info": judgment.insufficient_info,
        "defect_labels_a": judgment.defect_labels_a,
        "defect_labels_b": judgment.defect_labels_b,
    }


def dict_to_judgment(data: Dict[str, Any]) -> PairwiseJudgment:
    return PairwiseJudgment(
        preference_prob=data["preference_prob"],
        score_a=data.get("score_a"),
        score_b=data.get("score_b"),
        confidence=data["confidence"],
        winner=data["winner"],
        reasoning=data["reasoning"],
        tie_type=data["tie_type"],
        insufficient_info=data["insufficient_info"],
        defect_labels_a=data["defect_labels_a"],
        defect_labels_b=data["defect_labels_b"],
    )


def serialize_bidirectional_result(result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if result is None:
        return None

    return {
        "judgment_ab": judgment_to_dict(result.get("judgment_ab")),
        "judgment_ba": judgment_to_dict(result.get("judgment_ba")),
        "is_consistent": result.get("is_consistent"),
        "final_winner": result.get("final_winner"),
        "final_preference_prob": result.get("final_preference_prob"),
        "final_confidence": result.get("final_confidence"),
        "entropy": result.get("entropy"),
        "confidence_weight": result.get("confidence_weight"),
        "has_decisive_observation": result.get("has_decisive_observation"),
        "is_soft_tie_case": result.get("is_soft_tie_case"),
    }


class CriticCallRecorder:
    def __init__(self, critic: CriticEvaluator):
        self.critic = critic
        self.original = critic._call_critic
        self.calls: list[Dict[str, Any]] = []

    def __enter__(self) -> "CriticCallRecorder":
        def wrapped(prompt: str, *args, **kwargs):
            raw_response = self.original(prompt, *args, **kwargs)
            parsed = self.critic._extract_and_fix_json_v2(raw_response) if raw_response else None
            self.calls.append(
                {
                    "prompt": prompt,
                    "prompt_chars": len(prompt or ""),
                    "raw_response": raw_response or "",
                    "raw_response_chars": len(raw_response or ""),
                    "parse_success": parsed is not None,
                    "parsed": parsed,
                    "prompt_type": (
                        "forced_choice"
                        if "Your previous answer was invalid because it did not choose a winner." in (prompt or "")
                        else "standard"
                    ),
                }
            )
            return raw_response

        self.critic._call_critic = wrapped
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.critic._call_critic = self.original


def run_direction_with_trace(
    critic: CriticEvaluator,
    query: str,
    response_a: str,
    response_b: str,
    capability: str,
    max_retries: int,
) -> Dict[str, Any]:
    with CriticCallRecorder(critic) as recorder:
        judgment = critic.evaluate_pair(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=capability,
            max_retries=max_retries,
        )

    return {
        "success": judgment is not None,
        "judgment": judgment_to_dict(judgment),
        "attempts": recorder.calls,
    }


def classify_round(forward: Dict[str, Any], reverse: Dict[str, Any], reconciled: Optional[Dict[str, Any]]) -> str:
    if not forward["success"]:
        return "forward_direction_failed"
    if not reverse["success"]:
        return "reverse_direction_failed"
    if reconciled is None:
        return "reconcile_failed"
    if reconciled["is_consistent"]:
        return "consistent"
    return "hard_conflict"


def save_round(output_dir: Path, index: int, payload: Dict[str, Any]) -> None:
    round_dir = output_dir / f"round_{index:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    (round_dir / "round_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for direction_name in ("forward", "reverse"):
        direction = payload[direction_name]
        for attempt_index, attempt in enumerate(direction.get("attempts", []), start=1):
            (round_dir / f"{direction_name}_attempt_{attempt_index:02d}_prompt.txt").write_text(
                attempt.get("prompt", ""),
                encoding="utf-8",
            )
            (round_dir / f"{direction_name}_attempt_{attempt_index:02d}_raw.txt").write_text(
                attempt.get("raw_response", ""),
                encoding="utf-8",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a real failed PairRank-Bench smoke-test match")
    parser.add_argument("--results-file", default="data/smoke_test_results.json")
    parser.add_argument("--match-id", default="", help="Exact match_id to replay")
    parser.add_argument("--query-id", type=int, default=None, help="Replay the first failed match for this query_id")
    parser.add_argument("--rounds", type=int, default=8, help="How many repeated bidirectional rounds to run")
    parser.add_argument("--max-retries", type=int, default=3, help="Per-direction critic retries inside evaluate_pair")
    parser.add_argument(
        "--regenerate-missing-responses",
        action="store_true",
        help="If response cache is missing, call the evaluation models again and save new cached responses",
    )
    parser.add_argument("--output-dir", default="logs/real_failed_match_repro")
    parser.add_argument("--log", default="logs/real_failed_match_repro.log")
    args = parser.parse_args()

    logger = build_logger(ROOT_DIR / args.log)
    results_path = ROOT_DIR / args.results_file
    match = load_smoke_match(results_path, match_id=args.match_id, query_id=args.query_id)

    query_manager = load_query_manager()
    query = query_manager.get_query_by_id(int(match["query_id"]))
    if query is None:
        raise ValueError(f"query_id not found in annotated queries: {match['query_id']}")

    registry = load_model_registry()
    response_a = ensure_response_text(
        registry=registry,
        model_name=match["model_a"],
        query_id=query.query_id,
        query_text=query.text,
        regenerate_missing=args.regenerate_missing_responses,
        logger=logger,
    )
    response_b = ensure_response_text(
        registry=registry,
        model_name=match["model_b"],
        query_id=query.query_id,
        query_text=query.text,
        regenerate_missing=args.regenerate_missing_responses,
        logger=logger,
    )

    critic = load_critic()

    output_dir = ROOT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    base_payload = {
        "selected_match": match,
        "query": {
            "query_id": query.query_id,
            "sampled_dimension": match.get("sampled_dimension"),
            "text": query.text,
            "capability_mask": query.capability_mask,
            "domain_tags": query.domain_tags,
            "language_tags": query.language_tags,
        },
        "response_a": {
            "model_name": match["model_a"],
            "source": response_a["source"],
            "content": response_a["content"],
            "metadata": response_a["metadata"],
        },
        "response_b": {
            "model_name": match["model_b"],
            "source": response_b["source"],
            "content": response_b["content"],
            "metadata": response_b["metadata"],
        },
    }
    (output_dir / "case_snapshot.json").write_text(
        json.dumps(base_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "query.txt").write_text(query.text, encoding="utf-8")
    (output_dir / "response_a.txt").write_text(response_a["content"], encoding="utf-8")
    (output_dir / "response_b.txt").write_text(response_b["content"], encoding="utf-8")

    logger.info("Replaying match_id=%s query_id=%s capability=%s rounds=%s", match["match_id"], query.query_id, match.get("sampled_dimension"), args.rounds)

    summary_counter: Counter[str] = Counter()
    forward_winners: Counter[str] = Counter()
    reverse_winners: Counter[str] = Counter()
    normalized_reverse_winners: Counter[str] = Counter()
    final_winners: Counter[str] = Counter()
    rounds_payload = []

    for index in range(1, args.rounds + 1):
        logger.info("Replay round %s/%s", index, args.rounds)
        forward = run_direction_with_trace(
            critic=critic,
            query=query.text,
            response_a=response_a["content"],
            response_b=response_b["content"],
            capability=match["sampled_dimension"],
            max_retries=args.max_retries,
        )
        reverse = run_direction_with_trace(
            critic=critic,
            query=query.text,
            response_a=response_b["content"],
            response_b=response_a["content"],
            capability=match["sampled_dimension"],
            max_retries=args.max_retries,
        )

        classification = "reconcile_failed"
        round_result = None
        if forward["success"] and reverse["success"]:
            forward_winner = forward["judgment"]["winner"]
            reverse_winner = reverse["judgment"]["winner"]
            forward_winners[forward_winner] += 1
            reverse_winners[reverse_winner] += 1
            normalized_reverse = "B" if reverse_winner == "A" else "A" if reverse_winner == "B" else reverse_winner
            normalized_reverse_winners[normalized_reverse] += 1

            judgment_ab = dict_to_judgment(forward["judgment"])
            judgment_ba = dict_to_judgment(reverse["judgment"])
            round_result = critic._reconcile_bidirectional_judgments(judgment_ab, judgment_ba)
            classification = classify_round(forward, reverse, round_result)
            final_winners[round_result["final_winner"]] += 1
        else:
            classification = classify_round(forward, reverse, None)
            if forward["success"]:
                forward_winners[forward["judgment"]["winner"]] += 1
            else:
                forward_winners["FAIL"] += 1
            if reverse["success"]:
                reverse_winners[reverse["judgment"]["winner"]] += 1
            else:
                reverse_winners["FAIL"] += 1

        summary_counter[classification] += 1

        payload = {
            "round": index,
            "classification": classification,
            "forward": forward,
            "reverse": reverse,
            "bidirectional_result": serialize_bidirectional_result(round_result),
        }
        rounds_payload.append(payload)
        save_round(output_dir, index, payload)

        logger.info(
            "Round %s result: %s | forward=%s | reverse=%s | final=%s",
            index,
            classification,
            forward["judgment"]["winner"] if forward["success"] else "FAIL",
            reverse["judgment"]["winner"] if reverse["success"] else "FAIL",
            round_result["final_winner"] if round_result else "FAIL",
        )

    summary = {
        "config": {
            "results_file": args.results_file,
            "match_id": match["match_id"],
            "query_id": query.query_id,
            "sampled_dimension": match["sampled_dimension"],
            "rounds": args.rounds,
            "max_retries": args.max_retries,
            "regenerate_missing_responses": args.regenerate_missing_responses,
        },
        "summary": {
            "classification_counts": dict(summary_counter),
            "forward_winner_counts": dict(forward_winners),
            "reverse_winner_counts": dict(reverse_winners),
            "normalized_reverse_winner_counts": dict(normalized_reverse_winners),
            "final_winner_counts": dict(final_winners),
        },
        "rounds": rounds_payload,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== SELECTED MATCH ===")
    print(json.dumps(match, ensure_ascii=False, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2))
    print(f"\nDetailed outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
