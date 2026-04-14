import json
import logging
import math
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from models import PairwiseJudgment

logger = logging.getLogger(__name__)

RUBRIC_PROMPT = """You are designing a writing evaluation rubric.

Task context:
- Query: {query}
- Domain1: {domain1}
- Domain2: {domain2}
- Sampled capability tag for analytics only: {capability}

Return JSON only.
Use exactly {rubric_count} criteria.
Each criterion must be specific to this task.
Weights should sum to 1.0.
Keep `focus` and `fatal_flaw_check` under 14 words.

Schema:
{{
  "rubric": [
    {{
      "criterion": "name",
      "weight": 0.25,
      "focus": "short phrase",
      "fatal_flaw_check": "short phrase"
    }}
  ]
}}
"""

POINTWISE_PROMPT = """You are an independent writing examiner.

Task context:
- Query: {query}
- Domain1: {domain1}
- Domain2: {domain2}

Rubric:
{rubric_json}

Important rules:
- Evaluate this response alone.
- Do not compare it to any other response.
- Ground every judgment in the response text.
- Keep all text fields short.
- `evidence` must be a short quote or phrase, at most 12 words.
- `strengths`, `weaknesses`, `details`, and `summary` must each be at most 18 words.
- Use exactly the rubric criteria provided.
- Check fatal flaws carefully: hallucination, format violation, missing constraints, major omission.

Return JSON only with this schema:
{{
  "criteria": [
    {{
      "criterion": "name",
      "score": 8.4,
      "evidence": "short quote",
      "strengths": "short phrase",
      "weaknesses": "short phrase"
    }}
  ],
  "penalties": [
    {{
      "penalty_type": "hallucination",
      "found": false,
      "details": "short phrase",
      "severity": "none"
    }}
  ],
  "summary": "short overall note"
}}

Response:
{response}
"""

COMPARISON_PROMPT = """You are reconciling two independent writing evaluations.

Task context:
- Query: {query}
- Domain1: {domain1}
- Domain2: {domain2}

Rubric:
{rubric_json}

Evaluation A:
{evaluation_a_json}

Evaluation B:
{evaluation_b_json}

Your job:
1. Build a feature alignment sheet criterion by criterion.
2. For each criterion, state A's core advantage, B's core advantage, and which is closer to the rubric.
3. Build criterion assessments from the two independent evaluations.
4. Focus on subtle differences and fatal flaws.
5. Do not assume A is better because it appears first.

Keep all text fields short.
`a_core_advantage`, `b_core_advantage`, `why`, `analysis_a`, `analysis_b`, and `reasoning` must each be at most 18 words.
Use exactly the rubric criteria provided.

Return JSON only with this schema:
{{
  "feature_alignment": [
    {{
      "criterion": "name",
      "a_core_advantage": "short phrase",
      "b_core_advantage": "short phrase",
      "closer_to_requirement": "A",
      "why": "short phrase"
    }}
  ],
  "criterion_assessments": [
    {{
      "criterion": "name",
      "analysis_a": "short phrase",
      "analysis_b": "short phrase",
      "edge": "A"
    }}
  ],
  "reasoning": "short synthesis"
}}
"""


class DynamicLLMJudge:
    def __init__(self, critic_model_path: str, use_transformers: bool = True, runtime_config: Optional[Dict[str, Any]] = None):
        self.runtime_config = runtime_config or {}
        self.backend = str(self.runtime_config.get("backend", "openai_compatible"))
        self.model_name = self.runtime_config.get("model_name") or self.runtime_config.get("model_id") or critic_model_path
        self.model_id = self.runtime_config.get("model_id") or critic_model_path
        self.dynamic_rubric_count = int(self.runtime_config.get("dynamic_rubric_count", 4))
        self.max_query_chars = int(self.runtime_config.get("max_query_chars", 3000))
        self.max_response_chars = int(self.runtime_config.get("max_response_chars", 4500))
        self.max_reasoning_chars = int(self.runtime_config.get("max_reasoning_chars", 500))
        self.max_tokens = int(self.runtime_config.get("max_tokens", 1200))
        self.temperature = float(self.runtime_config.get("temperature", 0.1))
        self.top_p = float(self.runtime_config.get("top_p", 0.9))
        self.timeout = float(self.runtime_config.get("request_timeout_seconds", 180))
        self.force_json_response = bool(self.runtime_config.get("force_json_response", True))
        self.client = OpenAI(
            api_key=self.runtime_config.get("api_key", ""),
            base_url=self.runtime_config.get("api_endpoint", ""),
        )

    def _clip(self, text: str, limit: int) -> str:
        text = text or ""
        return text if len(text) <= limit else text[: limit - 18] + "\n...[TRUNCATED]..."

    def _build_rubric_prompt(self, query: str, capability: str, domain1: Optional[str] = None, domain2: Optional[str] = None) -> str:
        return RUBRIC_PROMPT.format(
            query=self._clip(query, self.max_query_chars),
            domain1=(domain1 or "Unknown").strip() or "Unknown",
            domain2=(domain2 or "Unknown").strip() or "Unknown",
            capability=capability,
            rubric_count=self.dynamic_rubric_count,
        )

    def _build_pointwise_prompt(
        self,
        query: str,
        response: str,
        rubric: List[Dict[str, Any]],
        domain1: Optional[str] = None,
        domain2: Optional[str] = None,
    ) -> str:
        return POINTWISE_PROMPT.format(
            query=self._clip(query, self.max_query_chars),
            domain1=(domain1 or "Unknown").strip() or "Unknown",
            domain2=(domain2 or "Unknown").strip() or "Unknown",
            rubric_json=json.dumps(rubric, ensure_ascii=False, indent=2),
            response=self._clip(response, self.max_response_chars),
        )

    def _build_comparison_prompt(
        self,
        query: str,
        rubric: List[Dict[str, Any]],
        evaluation_a: Dict[str, Any],
        evaluation_b: Dict[str, Any],
        domain1: Optional[str] = None,
        domain2: Optional[str] = None,
    ) -> str:
        return COMPARISON_PROMPT.format(
            query=self._clip(query, self.max_query_chars),
            domain1=(domain1 or "Unknown").strip() or "Unknown",
            domain2=(domain2 or "Unknown").strip() or "Unknown",
            rubric_json=json.dumps(rubric, ensure_ascii=False, indent=2),
            evaluation_a_json=json.dumps(evaluation_a, ensure_ascii=False, indent=2),
            evaluation_b_json=json.dumps(evaluation_b, ensure_ascii=False, indent=2),
        )

    def _json_candidates(self, text: str) -> List[str]:
        out, depth, start, in_string, escape = [], 0, None, False, False
        for i, ch in enumerate(text or ""):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    out.append(text[start : i + 1])
        return out

    def _normalize_rubric(self, rubric: Any) -> List[Dict[str, Any]]:
        if not isinstance(rubric, list):
            return []
        normalized = []
        for item in rubric:
            if not isinstance(item, dict):
                continue
            criterion = str(item.get("criterion", "")).strip()
            focus = str(item.get("focus", "")).strip()
            fatal_flaw_check = str(item.get("fatal_flaw_check", "")).strip()
            if not criterion:
                continue
            try:
                weight = float(item.get("weight", 0.0))
            except Exception:
                weight = 0.0
            normalized.append(
                {
                    "criterion": criterion,
                    "weight": weight,
                    "focus": focus[: self.max_reasoning_chars],
                    "fatal_flaw_check": fatal_flaw_check[: self.max_reasoning_chars],
                }
            )
        if len(normalized) != self.dynamic_rubric_count:
            return []
        total_weight = sum(item["weight"] for item in normalized)
        if total_weight > 0:
            for item in normalized:
                item["weight"] = round(item["weight"] / total_weight, 3)
        return normalized

    def _normalize_pointwise_evaluation(self, payload: Any) -> Dict[str, List[Dict[str, Any]]]:
        if not isinstance(payload, dict):
            return {}
        normalized: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": []}
        for side in ["A", "B"]:
            items = payload.get(side, [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                criterion = str(item.get("criterion", "")).strip()
                evidence = str(item.get("evidence", "")).strip()
                strengths = str(item.get("strengths", "")).strip()
                weaknesses = str(item.get("weaknesses", "")).strip()
                if not criterion:
                    continue
                try:
                    score = float(item.get("score"))
                except Exception:
                    continue
                if not (0.0 <= score <= 10.0):
                    continue
                normalized[side].append(
                    {
                        "criterion": criterion,
                        "score": round(score, 3),
                        "evidence": evidence[: self.max_reasoning_chars],
                        "strengths": strengths[: self.max_reasoning_chars],
                        "weaknesses": weaknesses[: self.max_reasoning_chars],
                    }
                )
        if len(normalized["A"]) != self.dynamic_rubric_count or len(normalized["B"]) != self.dynamic_rubric_count:
            return {}
        return normalized

    def _normalize_feature_alignment(self, payload: Any) -> List[Dict[str, Any]]:
        if not isinstance(payload, list):
            return []
        normalized = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            criterion = str(item.get("criterion", "")).strip()
            a_core_advantage = str(item.get("a_core_advantage", "")).strip()
            b_core_advantage = str(item.get("b_core_advantage", "")).strip()
            closer = str(item.get("closer_to_requirement", "")).strip().upper()
            why = str(item.get("why", "")).strip()
            if not criterion:
                continue
            if closer not in {"A", "B", "TIE"}:
                closer = "TIE"
            normalized.append(
                {
                    "criterion": criterion,
                    "a_core_advantage": a_core_advantage[: self.max_reasoning_chars],
                    "b_core_advantage": b_core_advantage[: self.max_reasoning_chars],
                    "closer_to_requirement": closer,
                    "why": why[: self.max_reasoning_chars],
                }
            )
        if len(normalized) != self.dynamic_rubric_count:
            return []
        return normalized

    def _normalize_penalty_assessment(self, payload: Any) -> Dict[str, List[Dict[str, Any]]]:
        if not isinstance(payload, dict):
            return {}
        normalized: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": []}
        for side in ["A", "B"]:
            items = payload.get(side, [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                penalty_type = str(item.get("penalty_type", "")).strip()
                details = str(item.get("details", "")).strip()
                severity = str(item.get("severity", "")).strip().lower()
                found = bool(item.get("found", False))
                if not penalty_type:
                    continue
                if severity not in {"none", "low", "medium", "high", "critical"}:
                    severity = "none"
                normalized[side].append(
                    {
                        "penalty_type": penalty_type,
                        "found": found,
                        "details": details[: self.max_reasoning_chars],
                        "severity": severity,
                    }
                )
        if not normalized["A"] and not normalized["B"]:
            return {}
        return normalized

    def _normalize_criterion_assessments(
        self,
        payload: Any,
        pointwise_evaluation: Dict[str, List[Dict[str, Any]]],
        feature_alignment: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        normalized = []
        if isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict):
                    continue
                criterion = str(item.get("criterion", "")).strip()
                analysis_a = str(item.get("analysis_a", "")).strip()
                analysis_b = str(item.get("analysis_b", "")).strip()
                edge = str(item.get("edge", "")).strip().upper()
                if not criterion or not analysis_a or not analysis_b:
                    continue
                if edge not in {"A", "B", "TIE"}:
                    edge = "TIE"
                normalized.append(
                    {
                        "criterion": criterion,
                        "analysis_a": analysis_a[: self.max_reasoning_chars],
                        "analysis_b": analysis_b[: self.max_reasoning_chars],
                        "edge": edge,
                    }
                )
        if normalized:
            if len(normalized) != self.dynamic_rubric_count:
                return []
            return normalized

        a_map = {item["criterion"]: item for item in pointwise_evaluation.get("A", [])}
        b_map = {item["criterion"]: item for item in pointwise_evaluation.get("B", [])}
        for item in feature_alignment:
            criterion = item["criterion"]
            a_item = a_map.get(criterion, {})
            b_item = b_map.get(criterion, {})
            normalized.append(
                {
                    "criterion": criterion,
                    "analysis_a": (a_item.get("strengths") or a_item.get("weaknesses") or a_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "analysis_b": (b_item.get("strengths") or b_item.get("weaknesses") or b_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "edge": item.get("closer_to_requirement", "TIE"),
                }
            )
        normalized = [item for item in normalized if item["criterion"]]
        if len(normalized) != self.dynamic_rubric_count:
            return []
        return normalized

    def _normalize_penalty_list(self, payload: Any) -> List[Dict[str, Any]]:
        if not isinstance(payload, list):
            return []
        normalized = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            penalty_type = str(item.get("penalty_type", "")).strip()
            details = str(item.get("details", "")).strip()
            severity = str(item.get("severity", "")).strip().lower()
            found = bool(item.get("found", False))
            if not penalty_type:
                continue
            if severity not in {"none", "low", "medium", "high", "critical"}:
                severity = "none"
            normalized.append(
                {
                    "penalty_type": penalty_type,
                    "found": found,
                    "details": details[: self.max_reasoning_chars],
                    "severity": severity,
                }
            )
        return normalized

    def _extract_json_dict(self, response: str) -> Optional[dict]:
        for candidate in reversed(self._json_candidates(response)):
            try:
                data = json.loads(candidate)
            except Exception:
                continue
            if isinstance(data, dict):
                return data
        return None

    def _extract_rubric_json(self, response: str) -> Optional[List[Dict[str, Any]]]:
        data = self._extract_json_dict(response)
        if not data:
            return None
        rubric = self._normalize_rubric(data.get("rubric", []))
        return rubric or None

    def _extract_pointwise_json(self, response: str, rubric: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        data = self._extract_json_dict(response)
        if not data:
            return None
        criteria = data.get("criteria", [])
        if not isinstance(criteria, list):
            return None
        normalized_criteria = {"A": criteria, "B": criteria}
        normalized_criteria = self._normalize_pointwise_evaluation(normalized_criteria)
        candidate_items = normalized_criteria.get("A", [])
        rubric_names = [item["criterion"] for item in rubric]
        item_names = [item["criterion"] for item in candidate_items]
        if rubric_names != item_names:
            return None
        return {
            "criteria": candidate_items,
            "penalties": self._normalize_penalty_list(data.get("penalties", [])),
            "summary": str(data.get("summary", "")).strip()[: self.max_reasoning_chars],
        }

    def _extract_comparison_json(
        self,
        response: str,
        pointwise_evaluation: Dict[str, List[Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        data = self._extract_json_dict(response)
        if not data:
            return None
        feature_alignment = self._normalize_feature_alignment(data.get("feature_alignment", []))
        criterion_assessments = self._normalize_criterion_assessments(
            data.get("criterion_assessments", []),
            pointwise_evaluation,
            feature_alignment,
        )
        if not feature_alignment or not criterion_assessments:
            return None
        return {
            "feature_alignment": feature_alignment,
            "criterion_assessments": criterion_assessments,
            "reasoning": str(data.get("reasoning", "")).strip()[: self.max_reasoning_chars],
        }

    def _call_critic(self, prompt: str, max_length: int = 1200, temperature: float = 0.1, top_p: float = 0.9, max_retries: int = 3) -> Optional[str]:
        for attempt in range(max_retries):
            kwargs = {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_length,
                "timeout": self.timeout,
            }
            try:
                if self.force_json_response:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self.client.chat.completions.create(**kwargs)
            except TypeError:
                kwargs.pop("response_format", None)
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                logger.warning("LLM judge call failed (%s/%s): %s", attempt + 1, max_retries, exc)
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                continue
            content = resp.choices[0].message.content or ""
            if content.strip():
                return content
        return None

    def _request_json(self, prompt: str, extractor, max_retries: int) -> Optional[Any]:
        for _ in range(max_retries):
            raw = self._call_critic(
                prompt,
                max_length=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                max_retries=1,
            )
            data = extractor(raw or "")
            if data is not None:
                return data
        return None

    def _severity_penalty(self, severity: str, found: bool) -> float:
        if not found:
            return 0.0
        return {
            "none": 0.0,
            "low": 0.15,
            "medium": 0.4,
            "high": 0.85,
            "critical": 1.25,
        }.get((severity or "none").lower(), 0.0)

    def _compute_final_score(
        self,
        rubric: List[Dict[str, Any]],
        criteria: List[Dict[str, Any]],
        penalties: List[Dict[str, Any]],
    ) -> float:
        weight_map = {item["criterion"]: float(item["weight"]) for item in rubric}
        base_score = 0.0
        for item in criteria:
            weight = weight_map.get(item["criterion"], 0.0)
            base_score += float(item["score"]) * weight
        penalty_total = sum(self._severity_penalty(item.get("severity", "none"), bool(item.get("found"))) for item in penalties)
        return round(max(0.0, min(10.0, base_score - penalty_total)), 3)

    def _compute_confidence(
        self,
        score_a: float,
        score_b: float,
        feature_alignment: List[Dict[str, Any]],
        penalties_a: List[Dict[str, Any]],
        penalties_b: List[Dict[str, Any]],
    ) -> float:
        gap = abs(score_a - score_b)
        edge_a = sum(1 for item in feature_alignment if item.get("closer_to_requirement") == "A")
        edge_b = sum(1 for item in feature_alignment if item.get("closer_to_requirement") == "B")
        edge_gap = abs(edge_a - edge_b) / max(1, self.dynamic_rubric_count)
        penalty_gap = abs(
            sum(self._severity_penalty(item.get("severity", "none"), bool(item.get("found"))) for item in penalties_a)
            - sum(self._severity_penalty(item.get("severity", "none"), bool(item.get("found"))) for item in penalties_b)
        )
        confidence = 0.52 + min(0.23, gap / 4.0) + min(0.12, edge_gap * 0.12) + min(0.13, penalty_gap * 0.08)
        return round(max(0.5, min(0.95, confidence)), 3)

    def _synthesize_comparison_from_pointwise(
        self,
        pointwise_evaluation: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        a_map = {item["criterion"]: item for item in pointwise_evaluation.get("A", [])}
        b_map = {item["criterion"]: item for item in pointwise_evaluation.get("B", [])}
        feature_alignment = []
        criterion_assessments = []
        for criterion, a_item in a_map.items():
            b_item = b_map.get(criterion, {})
            score_a = float(a_item.get("score", 0.0))
            score_b = float(b_item.get("score", 0.0))
            closer = "A" if score_a > score_b else "B" if score_b > score_a else "TIE"
            feature_alignment.append(
                {
                    "criterion": criterion,
                    "a_core_advantage": (a_item.get("strengths") or a_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "b_core_advantage": (b_item.get("strengths") or b_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "closer_to_requirement": closer,
                    "why": "Higher independent criterion score"[: self.max_reasoning_chars],
                }
            )
            criterion_assessments.append(
                {
                    "criterion": criterion,
                    "analysis_a": (a_item.get("strengths") or a_item.get("weaknesses") or a_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "analysis_b": (b_item.get("strengths") or b_item.get("weaknesses") or b_item.get("evidence") or "")[: self.max_reasoning_chars],
                    "edge": closer,
                }
            )
        return {
            "feature_alignment": feature_alignment,
            "criterion_assessments": criterion_assessments,
            "reasoning": "Winner derived from independent scoring and penalties."[: self.max_reasoning_chars],
        }

    def _judge_once(self, query: str, response_a: str, response_b: str, capability: str, domain1: Optional[str], domain2: Optional[str], max_retries: int) -> Optional[dict]:
        rubric = self._request_json(
            self._build_rubric_prompt(query, capability, domain1, domain2),
            self._extract_rubric_json,
            max_retries=max_retries,
        )
        if not rubric:
            return None

        pointwise_a = self._request_json(
            self._build_pointwise_prompt(query, response_a, rubric, domain1, domain2),
            lambda raw: self._extract_pointwise_json(raw, rubric),
            max_retries=max_retries,
        )
        if not pointwise_a:
            return None

        pointwise_b = self._request_json(
            self._build_pointwise_prompt(query, response_b, rubric, domain1, domain2),
            lambda raw: self._extract_pointwise_json(raw, rubric),
            max_retries=max_retries,
        )
        if not pointwise_b:
            return None

        pointwise_evaluation = {
            "A": pointwise_a["criteria"],
            "B": pointwise_b["criteria"],
        }
        comparison = self._request_json(
            self._build_comparison_prompt(query, rubric, pointwise_a, pointwise_b, domain1, domain2),
            lambda raw: self._extract_comparison_json(raw, pointwise_evaluation),
            max_retries=max(1, min(2, max_retries)),
        )
        if not comparison:
            comparison = self._synthesize_comparison_from_pointwise(pointwise_evaluation)

        penalty_assessment = {
            "A": pointwise_a.get("penalties", []),
            "B": pointwise_b.get("penalties", []),
        }
        score_a = self._compute_final_score(rubric, pointwise_a["criteria"], penalty_assessment["A"])
        score_b = self._compute_final_score(rubric, pointwise_b["criteria"], penalty_assessment["B"])
        if abs(score_a - score_b) < 1e-6:
            edge_a = sum(1 for item in comparison["feature_alignment"] if item.get("closer_to_requirement") == "A")
            edge_b = sum(1 for item in comparison["feature_alignment"] if item.get("closer_to_requirement") == "B")
            if edge_a != edge_b:
                if edge_a > edge_b:
                    score_a = round(min(10.0, score_a + 0.01), 3)
                else:
                    score_b = round(min(10.0, score_b + 0.01), 3)
        if abs(score_a - score_b) < 1e-6:
            score_a = round(min(10.0, score_a + 0.01), 3)
        winner = "A" if score_a > score_b else "B"
        confidence = self._compute_confidence(
            score_a,
            score_b,
            comparison["feature_alignment"],
            penalty_assessment["A"],
            penalty_assessment["B"],
        )
        return {
            "rubric": rubric,
            "pointwise_evaluation": pointwise_evaluation,
            "feature_alignment": comparison["feature_alignment"],
            "penalty_assessment": penalty_assessment,
            "criterion_assessments": comparison["criterion_assessments"],
            "score_a": score_a,
            "score_b": score_b,
            "winner": winner,
            "confidence": confidence,
            "reasoning": comparison.get("reasoning", "") or "Winner derived from independent point-wise evaluation.",
        }

    def evaluate_pair(self, query: str, response_a: str, response_b: str, capability: str, domain1: Optional[str] = None, domain2: Optional[str] = None, max_retries: int = 3) -> Optional[PairwiseJudgment]:
        data = self._judge_once(query, response_a, response_b, capability, domain1, domain2, max_retries)
        if not data:
            return None
        gap = data["score_a"] - data["score_b"]
        pref = max(0.0, min(1.0, 0.5 + max(-1.0, min(1.0, gap / 10.0)) * 0.5))
        return PairwiseJudgment(
            preference_prob=pref,
            score_a=data["score_a"],
            score_b=data["score_b"],
            rubric=data.get("rubric", []),
            criterion_assessments=data.get("criterion_assessments", []),
            pointwise_evaluation=data.get("pointwise_evaluation", {}),
            feature_alignment=data.get("feature_alignment", []),
            penalty_assessment=data.get("penalty_assessment", {}),
            reasoning=data["reasoning"],
            confidence=data["confidence"],
            winner=data["winner"],
            tie_type=None,
            insufficient_info=False,
        )

    def _swap_feature_alignment(self, feature_alignment: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        swapped = []
        for item in feature_alignment:
            closer = item.get("closer_to_requirement", "TIE")
            swapped.append(
                {
                    "criterion": item.get("criterion", ""),
                    "a_core_advantage": item.get("b_core_advantage", ""),
                    "b_core_advantage": item.get("a_core_advantage", ""),
                    "closer_to_requirement": "B" if closer == "A" else "A" if closer == "B" else "TIE",
                    "why": item.get("why", ""),
                }
            )
        return swapped

    def _swap_criterion_assessments(self, criterion_assessments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        swapped = []
        for item in criterion_assessments:
            edge = item.get("edge", "TIE")
            swapped.append(
                {
                    "criterion": item.get("criterion", ""),
                    "analysis_a": item.get("analysis_b", ""),
                    "analysis_b": item.get("analysis_a", ""),
                    "edge": "B" if edge == "A" else "A" if edge == "B" else "TIE",
                }
            )
        return swapped

    def _mirror_judgment(self, judgment: PairwiseJudgment) -> PairwiseJudgment:
        winner = "B" if judgment.winner == "A" else "A" if judgment.winner == "B" else judgment.winner
        return PairwiseJudgment(
            preference_prob=1.0 - judgment.preference_prob,
            score_a=judgment.score_b,
            score_b=judgment.score_a,
            rubric=list(judgment.rubric),
            criterion_assessments=self._swap_criterion_assessments(judgment.criterion_assessments),
            pointwise_evaluation={
                "A": list(judgment.pointwise_evaluation.get("B", [])),
                "B": list(judgment.pointwise_evaluation.get("A", [])),
            },
            feature_alignment=self._swap_feature_alignment(judgment.feature_alignment),
            penalty_assessment={
                "A": list(judgment.penalty_assessment.get("B", [])),
                "B": list(judgment.penalty_assessment.get("A", [])),
            },
            reasoning=judgment.reasoning,
            confidence=judgment.confidence,
            winner=winner,
            tie_type=judgment.tie_type,
            insufficient_info=judgment.insufficient_info,
        )

    def evaluate_pair_bidirectional(self, query: str, response_a: str, response_b: str, capability: str, domain1: Optional[str] = None, domain2: Optional[str] = None, max_retries: int = 3) -> Optional[Dict[str, Any]]:
        ab = self.evaluate_pair(query, response_a, response_b, capability, domain1, domain2, max_retries)
        ba = self._mirror_judgment(ab) if ab else None
        if not ab or not ba:
            return None
        return self._reconcile_bidirectional_judgments(ab, ba)

    def _reconcile_bidirectional_judgments(self, judgment_ab: PairwiseJudgment, judgment_ba: PairwiseJudgment) -> Dict[str, Any]:
        prob_a_from_ba = 1.0 - judgment_ba.preference_prob
        winner_ba = "B" if judgment_ba.winner == "A" else "A" if judgment_ba.winner == "B" else "TIE"
        is_consistent = judgment_ab.winner == winner_ba
        final_preference_prob = (judgment_ab.preference_prob + prob_a_from_ba) / 2.0
        final_confidence = (float(judgment_ab.confidence) + float(judgment_ba.confidence)) / 2.0
        if not is_consistent:
            final_confidence *= 0.5
        entropy = self._calculate_entropy(final_preference_prob)
        final_winner = "A" if is_consistent and final_preference_prob > 0.5 else "B" if is_consistent and final_preference_prob < 0.5 else "INCONSISTENT"
        return {
            "judgment_ab": judgment_ab,
            "judgment_ba": judgment_ba,
            "is_consistent": is_consistent,
            "final_winner": final_winner,
            "final_preference_prob": final_preference_prob,
            "final_confidence": final_confidence,
            "entropy": entropy,
            "confidence_weight": self._entropy_to_confidence_weight(entropy, final_confidence),
            "has_decisive_observation": True,
            "is_soft_tie_case": False,
        }

    def _calculate_entropy(self, preference_prob: float) -> float:
        p = max(1e-10, min(1.0 - 1e-10, preference_prob))
        q = 1.0 - p
        return -(p * math.log(p) + q * math.log(q))

    def _entropy_to_confidence_weight(self, entropy: float, base_confidence: float) -> float:
        return max(0.0, min(1.0, math.sqrt((1.0 - entropy / math.log(2)) * max(0.0, min(1.0, base_confidence)))))
