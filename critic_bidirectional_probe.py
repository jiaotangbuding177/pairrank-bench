"""
Probe bidirectional critic stability on one strong response and one weak response.

This script:
1. loads the local critic only
2. uses fixed query/response A/response B text files
3. runs forward and reverse judgments repeatedly
4. stores raw outputs and parsed judgments for each run
5. summarizes why bidirectional consistency fails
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


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("critic_bidirectional_probe")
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


def load_text(path_value: str) -> str:
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path.read_text(encoding="utf-8").strip()


def normalize_reverse_winner(winner: Optional[str]) -> Optional[str]:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return winner


def classify_pair(forward: Dict[str, Any], reverse: Dict[str, Any]) -> str:
    if not forward["call_success"] or not reverse["call_success"]:
        return "critic_call_failure"
    if not forward["parse_success"] or not reverse["parse_success"]:
        return "json_parse_failure"

    forward_winner = forward["parsed"]["winner"]
    reverse_winner = normalize_reverse_winner(reverse["parsed"]["winner"])

    if forward_winner == reverse_winner:
        return "consistent"
    if "TIE" in {forward_winner, reverse_winner}:
        return "winner_tie_mismatch"
    return "hard_a_b_conflict"


def run_direction(
    critic: CriticEvaluator,
    query: str,
    response_a: str,
    response_b: str,
    capability: str,
) -> Dict[str, Any]:
    prompt = critic._build_prompt(
        query=query,
        response_a=response_a,
        response_b=response_b,
        capability=capability,
    )
    raw_response = critic._call_critic(prompt)
    if not raw_response:
        return {
            "call_success": False,
            "parse_success": False,
            "prompt_chars": len(prompt),
            "raw_response": "",
            "parsed": None,
        }

    parsed = critic._extract_and_fix_json_v2(raw_response)
    return {
        "call_success": True,
        "parse_success": parsed is not None,
        "prompt_chars": len(prompt),
        "raw_response": raw_response,
        "parsed": parsed,
    }


def save_round(output_dir: Path, index: int, payload: Dict[str, Any]) -> None:
    round_dir = output_dir / f"round_{index:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    (round_dir / "forward_raw.txt").write_text(payload["forward"]["raw_response"], encoding="utf-8")
    (round_dir / "reverse_raw.txt").write_text(payload["reverse"]["raw_response"], encoding="utf-8")
    (round_dir / "round_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_notes(forward: Dict[str, Any], reverse: Dict[str, Any], classification: str) -> list[str]:
    notes = []
    if classification == "critic_call_failure":
        if not forward["call_success"]:
            notes.append("forward direction returned no usable critic output")
        if not reverse["call_success"]:
            notes.append("reverse direction returned no usable critic output")
    elif classification == "json_parse_failure":
        if forward["call_success"] and not forward["parse_success"]:
            notes.append("forward direction produced text but parsing failed")
        if reverse["call_success"] and not reverse["parse_success"]:
            notes.append("reverse direction produced text but parsing failed")
    elif classification == "winner_tie_mismatch":
        notes.append("one direction selected a winner while the reverse direction collapsed to TIE")
    elif classification == "hard_a_b_conflict":
        notes.append("forward and reverse directions disagree on the actual winner after position reversal")

    if forward["parse_success"] and reverse["parse_success"]:
        forward_conf = forward["parsed"]["confidence"]
        reverse_conf = reverse["parsed"]["confidence"]
        if min(forward_conf, reverse_conf) < 0.65:
            notes.append("at least one direction has relatively low confidence")

    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe critic bidirectional stability on fixed texts")
    parser.add_argument("--query-file", default="data/debug/query.txt")
    parser.add_argument("--response-a-file", default="data/debug/response_a.txt")
    parser.add_argument("--response-b-file", default="data/debug/response_b.txt")
    parser.add_argument("--capability", default="semantic_coherence")
    parser.add_argument("--rounds", type=int, default=8, help="How many repeated forward/reverse trials to run")
    parser.add_argument("--output-dir", default="logs/critic_bidirectional_probe")
    parser.add_argument("--log", default="logs/critic_bidirectional_probe.log")
    args = parser.parse_args()

    logger = build_logger(ROOT_DIR / args.log)
    critic = load_critic()

    query = load_text(args.query_file)
    response_a = load_text(args.response_a_file)
    response_b = load_text(args.response_b_file)

    output_dir = ROOT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting critic bidirectional probe")
    logger.info("capability=%s rounds=%s", args.capability, args.rounds)
    logger.info("query_chars=%s response_a_chars=%s response_b_chars=%s", len(query), len(response_a), len(response_b))

    summary_counter: Counter[str] = Counter()
    forward_winners: Counter[str] = Counter()
    reverse_winners: Counter[str] = Counter()
    rounds_payload = []

    for index in range(1, args.rounds + 1):
        logger.info("Running probe round %s/%s", index, args.rounds)
        forward = run_direction(
            critic=critic,
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=args.capability,
        )
        reverse = run_direction(
            critic=critic,
            query=query,
            response_a=response_b,
            response_b=response_a,
            capability=args.capability,
        )

        classification = classify_pair(forward, reverse)
        summary_counter[classification] += 1

        if forward["parse_success"]:
            forward_winners[forward["parsed"]["winner"]] += 1
        else:
            forward_winners["PARSE_FAIL"] += 1

        if reverse["parse_success"]:
            reverse_winners[reverse["parsed"]["winner"]] += 1
        else:
            reverse_winners["PARSE_FAIL"] += 1

        notes = build_notes(forward, reverse, classification)
        payload = {
            "round": index,
            "classification": classification,
            "notes": notes,
            "forward": forward,
            "reverse": reverse,
        }
        save_round(output_dir, index, payload)
        rounds_payload.append(payload)

        logger.info(
            "Round %s result: %s | forward=%s | reverse=%s",
            index,
            classification,
            forward["parsed"]["winner"] if forward["parse_success"] else "FAIL",
            reverse["parsed"]["winner"] if reverse["parse_success"] else "FAIL",
        )

    summary = {
        "config": {
            "capability": args.capability,
            "rounds": args.rounds,
            "query_file": args.query_file,
            "response_a_file": args.response_a_file,
            "response_b_file": args.response_b_file,
        },
        "summary": {
            "classification_counts": dict(summary_counter),
            "forward_winner_counts": dict(forward_winners),
            "reverse_winner_counts": dict(reverse_winners),
        },
        "rounds": rounds_payload,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== SUMMARY ===")
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2))
    print(f"\nDetailed outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
