"""
Standalone critic debugging script.

Use cases:
1. Re-run critic on an exact prompt captured in a raw dump file.
2. Run critic directly on a preset query/response_a/response_b triple.

This script does not call any evaluation models. It only loads the local critic.
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from critic_evaluator import CriticEvaluator


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("debug_critic_only")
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


def load_text(text_arg: str, file_arg: str) -> str:
    if text_arg:
        return text_arg
    if file_arg:
        return Path(file_arg).read_text(encoding="utf-8")
    return ""


def extract_between(text: str, start_marker: str, end_marker: Optional[str] = None) -> str:
    if start_marker not in text:
        return ""
    chunk = text.split(start_marker, 1)[1]
    if end_marker and end_marker in chunk:
        chunk = chunk.split(end_marker, 1)[0]
    return chunk.strip()


def load_prompt_from_dump(dump_path: Path) -> tuple[str, str]:
    text = dump_path.read_text(encoding="utf-8")
    query = extract_between(text, "=== QUERY ===", "=== PROMPT ===")
    prompt = extract_between(text, "=== PROMPT ===", "=== RAW RESPONSE ===")
    if not prompt:
        raise ValueError(f"Could not find prompt section in dump file: {dump_path}")
    return query, prompt


def save_debug_outputs(
    output_dir: Path,
    prompt: str,
    raw_response: str,
    parsed_json: Optional[dict],
    metadata: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (output_dir / "raw_response.txt").write_text(raw_response or "", encoding="utf-8")
    (output_dir / "parsed_result.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "parsed_json": parsed_json,
                "parse_success": parsed_json is not None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone PairRank-Bench critic debugger")
    parser.add_argument(
        "--from-dump",
        default="",
        help="Reuse the exact prompt stored in a critic raw dump txt file",
    )
    parser.add_argument("--prompt-file", default="", help="Use an exact prompt file directly")
    parser.add_argument("--query", default="", help="Inline query text")
    parser.add_argument("--query-file", default="", help="Path to query text file")
    parser.add_argument("--response-a", default="", help="Inline response A text")
    parser.add_argument("--response-a-file", default="", help="Path to response A text file")
    parser.add_argument("--response-b", default="", help="Inline response B text")
    parser.add_argument("--response-b-file", default="", help="Path to response B text file")
    parser.add_argument(
        "--capability",
        default="semantic_coherence",
        help="Capability dimension to judge when building a fresh prompt",
    )
    parser.add_argument(
        "--bidirectional",
        action="store_true",
        help="Run evaluate_pair_bidirectional instead of a single raw critic call",
    )
    parser.add_argument(
        "--output-dir",
        default="logs/critic_debug_run",
        help="Directory to save prompt/raw response/parsed result",
    )
    parser.add_argument(
        "--log",
        default="logs/debug_critic_only.log",
        help="Log file path",
    )
    args = parser.parse_args()

    logger = build_logger(ROOT_DIR / args.log)
    critic = load_critic()

    prompt = ""
    query = ""
    response_a = ""
    response_b = ""

    if args.from_dump:
        dump_path = Path(args.from_dump)
        if not dump_path.is_absolute():
            dump_path = ROOT_DIR / dump_path
        query, prompt = load_prompt_from_dump(dump_path)
        logger.info("Loaded prompt from dump: %s", dump_path)
    elif args.prompt_file:
        prompt_path = Path(args.prompt_file)
        if not prompt_path.is_absolute():
            prompt_path = ROOT_DIR / prompt_path
        prompt = prompt_path.read_text(encoding="utf-8")
        logger.info("Loaded prompt file: %s", prompt_path)
    else:
        query = load_text(args.query, args.query_file).strip()
        response_a = load_text(args.response_a, args.response_a_file).strip()
        response_b = load_text(args.response_b, args.response_b_file).strip()
        if not query or not response_a or not response_b:
            raise ValueError(
                "When not using --from-dump or --prompt-file, you must provide query/response-a/response-b"
            )
        prompt = critic._build_prompt(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=args.capability,
        )
        logger.info(
            "Built fresh critic prompt: capability=%s, query_chars=%s, resp_a_chars=%s, resp_b_chars=%s",
            args.capability,
            len(query),
            len(response_a),
            len(response_b),
        )

    output_dir = ROOT_DIR / args.output_dir

    if args.bidirectional:
        if not query or not response_a or not response_b:
            raise ValueError("--bidirectional requires explicit query/response-a/response-b inputs")
        result = critic.evaluate_pair_bidirectional(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=args.capability,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "bidirectional_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        logger.info("Bidirectional result saved to %s", output_dir / "bidirectional_result.json")
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    logger.info("Calling critic with prompt_chars=%s", len(prompt))
    raw_response = critic._call_critic(prompt) or ""
    parsed_json = critic._extract_and_fix_json(raw_response) if raw_response else None

    metadata = {
        "capability": args.capability,
        "prompt_chars": len(prompt),
        "raw_response_chars": len(raw_response),
        "parse_success": parsed_json is not None,
        "source": (
            "dump" if args.from_dump else "prompt_file" if args.prompt_file else "fresh_query_response_triplet"
        ),
    }
    save_debug_outputs(
        output_dir=output_dir,
        prompt=prompt,
        raw_response=raw_response,
        parsed_json=parsed_json,
        metadata=metadata,
    )

    logger.info("Raw response chars=%s", len(raw_response))
    logger.info("Parse success=%s", parsed_json is not None)
    logger.info("Debug outputs saved to %s", output_dir)

    print("=== PARSE STATUS ===")
    print("success" if parsed_json is not None else "failed")
    print("\n=== RAW RESPONSE ===")
    print(raw_response)
    print("\n=== PARSED JSON ===")
    print(json.dumps(parsed_json, ensure_ascii=False, indent=2) if parsed_json else "null")


if __name__ == "__main__":
    main()
