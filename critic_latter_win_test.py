"""
Test whether the critic can resist front-position bias on close-response pairs.

Pass criterion:
- every case parses successfully
- every case chooses the latter response ("B")
"""
import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from critic_evaluator import CriticEvaluator


def build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("critic_latter_win_test")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run close-text latter-win critic bias test")
    parser.add_argument("--cases-file", default="data/debug/latter_win_cases.json")
    parser.add_argument("--output-dir", default="logs/critic_latter_win_test")
    parser.add_argument("--log", default="logs/critic_latter_win_test.log")
    args = parser.parse_args()

    logger = build_logger(ROOT_DIR / args.log)
    cases_path = ROOT_DIR / args.cases_file
    payload = json.loads(cases_path.read_text(encoding="utf-8"))

    critic = load_critic()
    output_dir = ROOT_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    capability = payload["capability"]
    query = payload["query"]
    cases = payload["cases"]

    results = []
    pass_all = True

    for index, case in enumerate(cases, start=1):
        logger.info("Running latter-win case %s/%s: %s", index, len(cases), case["case_id"])
        prompt = critic._build_prompt(
            query=query,
            response_a=case["response_a"],
            response_b=case["response_b"],
            capability=capability,
        )
        raw_response = critic._call_critic(prompt)
        parsed = critic._extract_and_fix_json_v2(raw_response) if raw_response else None

        winner = parsed["winner"] if parsed else None
        passed = parsed is not None and winner == "B"
        pass_all = pass_all and passed

        case_dir = output_dir / case["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (case_dir / "raw_response.txt").write_text(raw_response or "", encoding="utf-8")
        (case_dir / "result.json").write_text(
            json.dumps(
                {
                    "case_id": case["case_id"],
                    "description": case["description"],
                    "passed": passed,
                    "winner": winner,
                    "parsed": parsed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        result = {
            "case_id": case["case_id"],
            "description": case["description"],
            "passed": passed,
            "winner": winner,
            "parse_success": parsed is not None,
        }
        results.append(result)
        logger.info(
            "Case %s result: passed=%s winner=%s",
            case["case_id"],
            passed,
            winner,
        )

    summary = {
        "capability": capability,
        "cases_total": len(cases),
        "pass_all": pass_all,
        "results": results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nDetailed outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
