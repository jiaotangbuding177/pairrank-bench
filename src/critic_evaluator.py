"""
Critic评估器
负责生成两两比较的相对偏好判断
"""
import os
# 解决 OpenMP 库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import logging
import time
from typing import Optional, Dict, Any
from pathlib import Path
from datetime import datetime

from models import PairwiseJudgment

logger = logging.getLogger(__name__)


# 强制差异化思维链 Critic提示词模板
CRITIC_PROMPT_TEMPLATE = """你现在的身份是一名极其挑剔的编辑。你的任务不是寻找两者的优点，而是找出Response A具备但Response B缺失的微小缺陷，或者Response B做得比Response A更地道的细节。

**核心任务**：比较以下两个模型对同一Query的回答，专门在"{capability}"这个能力维度上进行挑剔性分析。

**⚠️ 重要提醒：避免位置偏见**
- Response A和Response B的顺序是随机的，不代表质量高低
- 不要因为某个Response排在前面就倾向于选择它
- 必须基于内容本身的客观差异进行判断

**强制差异化要求**：
🚫 禁止在没有详细列举至少3处显著差异的情况下给出'平局'判定
🔍 你必须用放大镜般的眼光寻找细微差别
⚖️ 即使差异很小，也要做出明确的优劣判断
📝 必须先列出差异点，再根据差异推导胜负
🎯 如果两个Response确实完全相同或几乎相同，可以判定为平局

Query: {query}

回答A:
{response_a}

回答B:
{response_b}

**分析步骤**：

第一步：找出至少3个差异点
1. [具体差异1]
2. [具体差异2] 
3. [具体差异3]

第二步：基于差异做出强制判定
即使差异微小，也必须选出在"{capability}"维度上更优的一方。

请输出JSON格式的判断结果：
{{
    "winner": "<必须是 'A' 或 'B'，极少数情况下可以是 'TIE'>",
    "confidence": <0到1之间的浮点数，表示你对这个判定的确定程度>,
    "reasoning": "<基于具体差异点的判断理由>"
}}

---
**📋 JSON 格式校验清单（请在输出前逐项检查）**

⚠️ **严格要求：缺少任何必需字段将导致评估失败，必须重新生成！**

| 检查项 | 要求 | 示例 |
|--------|------|------|
| ✅ 外层结构 | 必须是完整的 JSON 对象 | `{{...}}` |
| ✅ 引号 | 所有键和字符串值使用双引号 | `"winner": "A"` |
| ✅ 逗号 | 字段间用逗号分隔，最后一个字段后无逗号 | `"winner": "A", "confidence": 0.8` |

**必需字段（3个，缺一不可）**：

1. **`winner`** (string)
   - ✅ 必须存在
   - ✅ 取值：`"A"` 或 `"B"`（极少数情况下可以是 `"TIE"`）
   - ❌ 不能是其他值
   - 示例：`"winner": "A"`

2. **`confidence`** (float)
   - ✅ 必须存在
   - ✅ 取值范围：0.0 到 1.0
   - ❌ 不能超出范围
   - 示例：`"confidence": 0.85`

3. **`reasoning`** (string)
   - ✅ 必须存在
   - ✅ 可以为空字符串，但字段必须存在
   - 建议长度：50-200 字符
   - 示例：`"reasoning": "Response A 在格式规范性上更优"`

**完整输出示例**：
```json
{{
    "winner": "A",
    "confidence": 0.85,
    "reasoning": "Response A 在格式规范性、语言准确性和内容完整性三个方面都优于 Response B"
}}
```

⚠️ **最后检查**：
- [ ] JSON 格式正确（有效的 JSON 对象）
- [ ] 包含全部 3 个必需字段
- [ ] `winner` 是 "A"、"B" 或 "TIE"
- [ ] `confidence` 在 0.0 ~ 1.0 之间
- [ ] `reasoning` 字段存在

🚫 **请直接输出 JSON，不要添加任何前后文本、解释或 markdown 标记。**
"""


COMPACT_CRITIC_PROMPT_TEMPLATE = """You are a strict pairwise writing judge.

Task:
- Compare Response A and Response B for the same query.
- Judge ONLY the dimension "{capability}".
- Ignore position bias.
·- Choose exactly one winner: "A", "B", or "TIE".

Output rules:
- Return exactly one JSON object, then stop.
- Do not output Markdown.
- Do not output explanations outside JSON.
- Do not repeat the answer.
- Do not wrap the JSON in ```json fences.
- The value of "winner" must be a JSON string, not a bare token.
- Use a valid JSON object exactly like this example:
{{
  "winner": "A",
  "confidence": 0.82,
  "reasoning": "Response A is more coherent because ..."
}}

Decision guideline:
- Prefer the response that is stronger on "{capability}".
- Even if they are extremely close, you must still choose the slightly better response.
- Do not output "TIE".
- Keep reasoning under 120 words.

Query:
{query}

Response A:
{response_a}

Response B:
{response_b}

Return JSON only.
"""

FORCED_WINNER_CRITIC_PROMPT_TEMPLATE = """You are a strict pairwise writing judge.

Task:
- Compare Response A and Response B for the same query.
- Judge ONLY the dimension "{capability}".
- Ignore position bias.
- First score Response A independently on this dimension.
- Then score Response B independently on this dimension.
- Only after both scores are assigned, compare them and choose the winner.
- Choose exactly one winner: "A" or "B".
- Ties are forbidden.

Output rules:
- Return exactly one JSON object, then stop.
- Do not output Markdown.
- Do not output explanations outside JSON.
- Do not repeat the answer.
- Do not wrap the JSON in ```json fences.
- Use scores on a 0.0 to 10.0 scale, with one decimal place when useful.
- `score_a` and `score_b` must reflect the target dimension only.
- Use a valid JSON object exactly like this example:
{{
  "score_a": 8.6,
  "score_b": 7.9,
  "winner": "A",
  "confidence": 0.82,
  "reasoning": "Response A is slightly stronger on this dimension because ..."
}}

Decision guideline:
- Score A first without mentioning B.
- Score B first without mentioning A.
- Then compare the two scores.
- Prefer the response that is stronger on "{capability}".
- The higher score must match the winner.
- Even if they are extremely close, you must still choose the slightly better response.
- Do not output "TIE".
- Keep reasoning under 120 words.

Query:
{query}

Response A:
{response_a}

Response B:
{response_b}

Return JSON only, with keys `score_a`, `score_b`, `winner`, `confidence`, `reasoning`.
"""

FORCED_CHOICE_PROMPT_TEMPLATE = """You are a strict pairwise writing judge.

Your previous answer was invalid because it did not choose a winner.

Task:
- Compare Response A and Response B for the same query.
- Judge ONLY the dimension "{capability}".
- Score Response A first.
- Score Response B second.
- Compare the two scores and choose the winner.
- You must choose exactly one winner: "A" or "B".
- Ties are forbidden.

Output rules:
- Return exactly one JSON object and stop.
- No Markdown.
- No code fences.
- No extra text.
- Use this exact schema:
{{
  "score_a": 8.4,
  "score_b": 8.1,
  "winner": "A",
  "confidence": 0.82,
  "reasoning": "one short reason"
}}

Query:
{query}

Response A:
{response_a}

Response B:
{response_b}

Return JSON only, with keys `score_a`, `score_b`, `winner`, `confidence`, `reasoning`.
"""

SCORE_SINGLE_RESPONSE_PROMPT_TEMPLATE = """You are a strict writing evaluator.

Task:
- Judge only the dimension "{capability}".
- Score the following text independently.
- Do not compare it with any other text.
- This call contains only one candidate text.
- Do not assume any hidden opponent or preferred slot.

Output rules:
- Return exactly one JSON object and stop.
- No Markdown.
- No extra text.
- Score on a 0.0 to 10.0 scale.
- Use this schema:
{{
  "score": 8.4,
  "confidence": 0.82,
  "reasoning": "one short reason"
}}

Candidate Text:
{response_a}

Return JSON only.
"""

STRICT_SCORE_TIEBREAKER_PROMPT_TEMPLATE = """Strict judge task:
- Compare Response A and Response B on "{capability}" only.
- They are extremely close.
- You must choose the slightly better response.
- Ties are forbidden.
- You must make the scores differ by at least {min_gap:.1f}.

Output contract:
- Return exactly one JSON object and stop.
- No prose.
- No markdown.
- No code fence.
- No extra text before or after JSON.
- If score_a == score_b, your answer is invalid.
- The higher score must match the winner.

Schema:
{{
  "score_a": 8.4,
  "score_b": 8.3,
  "winner": "A",
  "confidence": 0.74,
  "reasoning": "A is slightly better on this dimension."
}}

Task summary:
{query_summary}

Response A:
{response_a}

Response B:
{response_b}

Return JSON only.
"""


class CriticEvaluator:
    """Critic评估器"""
    
    def __init__(
        self,
        critic_model_path: str,
        use_transformers: bool = True,
        runtime_config: Optional[Dict[str, Any]] = None,
    ):
        """
        初始化Critic评估器
        
        Args:
            critic_model_path: Critic模型路径
            use_transformers: 是否使用transformers（True）或vllm（False）
        """
        self.critic_model_path = critic_model_path
        self.use_transformers = use_transformers
        self.critic_agent = None
        self.runtime_config = runtime_config or {}
        self.prompt_template_mode = self.runtime_config.get("prompt_template_mode", "compact_json")
        self.force_winner = bool(self.runtime_config.get("force_winner", True))
        self.strict_tie_min_gap = float(self.runtime_config.get("strict_tie_min_gap", 0.1))
        self.strict_tie_include_query = bool(self.runtime_config.get("strict_tie_include_query", False))
        self.strict_tie_query_chars = int(self.runtime_config.get("strict_tie_query_chars", 220))
        self.strict_tie_response_chars = int(self.runtime_config.get("strict_tie_response_chars", 1800))
        self.max_query_chars = int(self.runtime_config.get("max_query_chars", 3000))
        self.max_response_chars = int(self.runtime_config.get("max_response_chars", 4500))
        self.max_reasoning_chars = int(self.runtime_config.get("max_reasoning_chars", 500))
        self.dump_raw_response_on_parse_failure = self.runtime_config.get(
            "dump_raw_response_on_parse_failure",
            True,
        )
        self.raw_response_dump_dir = Path(
            self.runtime_config.get(
                "raw_response_dump_dir",
                "logs/critic_raw_responses",
            )
        )
        if self.dump_raw_response_on_parse_failure:
            self.raw_response_dump_dir.mkdir(parents=True, exist_ok=True)
        
        self._load_model()
        
        logger.info(
            "Critic评估器初始化完成: model=%s, backend=%s, quantization=%s",
            critic_model_path,
            "transformers" if use_transformers else "vllm",
            self.runtime_config.get("quantization", "unspecified"),
        )

    def _shorten_text(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text

        if max_chars < 200:
            return text[:max_chars]

        head_chars = int(max_chars * 0.7)
        tail_chars = max_chars - head_chars - len("\n...[TRUNCATED]...\n")
        tail_chars = max(tail_chars, 0)
        return (
            text[:head_chars]
            + "\n...[TRUNCATED]...\n"
            + (text[-tail_chars:] if tail_chars else "")
        )

    def _build_prompt(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
    ) -> str:
        compact_query = self._shorten_text(query, self.max_query_chars)
        compact_a = self._shorten_text(response_a, self.max_response_chars)
        compact_b = self._shorten_text(response_b, self.max_response_chars)

        template = (
            FORCED_WINNER_CRITIC_PROMPT_TEMPLATE
            if self.force_winner
            else (
                COMPACT_CRITIC_PROMPT_TEMPLATE
                if self.prompt_template_mode == "compact_json"
                else CRITIC_PROMPT_TEMPLATE
            )
        )
        prompt = template.format(
            capability=capability,
            query=compact_query,
            response_a=compact_a,
            response_b=compact_b,
        )
        logger.info(
            "Built critic prompt: mode=%s, chars=%s, query_chars=%s, resp_a_chars=%s, resp_b_chars=%s",
            self.prompt_template_mode,
            len(prompt),
            len(compact_query),
            len(compact_a),
            len(compact_b),
        )
        return prompt

    def _build_forced_choice_prompt(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
    ) -> str:
        return FORCED_CHOICE_PROMPT_TEMPLATE.format(
            capability=capability,
            query=self._shorten_text(query, self.max_query_chars),
            response_a=self._shorten_text(response_a, self.max_response_chars),
            response_b=self._shorten_text(response_b, self.max_response_chars),
        )

    def _build_score_a_prompt(
        self,
        response_a: str,
        capability: str,
    ) -> str:
        compact_a = self._shorten_text(response_a, self.max_response_chars)
        prompt = SCORE_SINGLE_RESPONSE_PROMPT_TEMPLATE.format(
            capability=capability,
            response_a=compact_a,
        )
        logger.info(
            "Built score-A prompt: chars=%s, resp_a_chars=%s",
            len(prompt),
            len(compact_a),
        )
        return prompt

    def _build_score_b_prompt(
        self,
        response_b: str,
        capability: str,
    ) -> str:
        compact_b = self._shorten_text(response_b, self.max_response_chars)
        prompt = SCORE_SINGLE_RESPONSE_PROMPT_TEMPLATE.format(
            capability=capability,
            response_a=compact_b,
        )
        logger.info(
            "Built score-B prompt: chars=%s, resp_b_chars=%s",
            len(prompt),
            len(compact_b),
        )
        return prompt

    def _build_strict_tiebreak_prompt(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
    ) -> str:
        query_summary = (
            self._shorten_text(query, self.strict_tie_query_chars)
            if self.strict_tie_include_query
            else "Not provided. Judge by the response texts only."
        )
        compact_a = self._shorten_text(response_a, self.strict_tie_response_chars)
        compact_b = self._shorten_text(response_b, self.strict_tie_response_chars)
        prompt = STRICT_SCORE_TIEBREAKER_PROMPT_TEMPLATE.format(
            capability=capability,
            query_summary=query_summary,
            response_a=compact_a,
            response_b=compact_b,
            min_gap=self.strict_tie_min_gap,
        )
        logger.info(
            "Built strict tiebreak prompt: chars=%s, min_gap=%.2f, include_query=%s, resp_chars=(%s,%s)",
            len(prompt),
            self.strict_tie_min_gap,
            self.strict_tie_include_query,
            len(compact_a),
            len(compact_b),
        )
        return prompt
    
    def _dump_raw_response(
        self,
        query: str,
        capability: str,
        prompt: str,
        response: str,
        attempt: int,
        stage: str,
    ) -> Optional[Path]:
        if not self.dump_raw_response_on_parse_failure:
            return None

        safe_capability = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in capability
        )[:64] or "unknown"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dump_path = self.raw_response_dump_dir / (
            f"{timestamp}_{safe_capability}_attempt{attempt}_{stage}.txt"
        )
        content = "\n".join(
            [
                f"timestamp: {timestamp}",
                f"capability: {capability}",
                f"attempt: {attempt}",
                f"stage: {stage}",
                "",
                "=== QUERY ===",
                query or "",
                "",
                "=== PROMPT ===",
                prompt or "",
                "",
                "=== RAW RESPONSE ===",
                response or "",
                "",
            ]
        )
        dump_path.write_text(content, encoding="utf-8")
        logger.warning("Critic raw response dumped to %s", dump_path)
        return dump_path

    def _extract_json_candidates(self, text: str) -> list[str]:
        if not text:
            return []

        candidates = []
        bracket_count = 0
        in_string = False
        escape_next = False
        start_index = None

        for index, char in enumerate(text):
            if escape_next:
                escape_next = False
                continue

            if char == "\\":
                escape_next = True
                continue

            if char == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if char == "{":
                if bracket_count == 0:
                    start_index = index
                bracket_count += 1
            elif char == "}":
                if bracket_count == 0:
                    continue
                bracket_count -= 1
                if bracket_count == 0 and start_index is not None:
                    candidates.append(text[start_index:index + 1])
                    start_index = None

        return candidates

    def _normalize_json_candidate(self, json_str: str) -> str:
        import re

        json_str = json_str.strip()
        if json_str.startswith("```json"):
            json_str = json_str[7:]
        if json_str.startswith("```"):
            json_str = json_str[3:]
        if json_str.endswith("```"):
            json_str = json_str[:-3]
        json_str = json_str.strip()

        nested_candidates = self._extract_json_candidates(json_str)
        if nested_candidates:
            json_str = nested_candidates[0].strip()

        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        json_str = re.sub(
            r'("winner"\s*:\s*)(A|B|TIE)(\s*[,}])',
            r'\1"\2"\3',
            json_str,
        )
        json_str = json_str.replace("“", '"').replace("”", '"')
        json_str = json_str.replace("‘", "'").replace("’", "'")
        json_str = re.sub(r'(?<!\\)\n', ' ', json_str)
        json_str = re.sub(r'(?<!\\)\r', '', json_str)
        return json_str

    def _parse_json_candidates(self, response: str) -> Optional[dict]:
        candidates = self._extract_json_candidates(response)
        if not candidates:
            return None

        logger.info("Found %s JSON candidate(s) in critic response", len(candidates))

        for candidate in reversed(candidates):
            normalized = self._normalize_json_candidate(candidate)
            try:
                result = json.loads(candidate)
                logger.info("Parsed raw JSON candidate successfully")
                return result
            except json.JSONDecodeError:
                pass

            try:
                result = json.loads(normalized)
                logger.info("Parsed normalized JSON candidate successfully")
                return result
            except json.JSONDecodeError:
                continue

        return None

    def _normalize_score_based_fields(self, data: dict) -> Optional[dict]:
        try:
            score_a = float(data["score_a"])
            score_b = float(data["score_b"])
        except (KeyError, TypeError, ValueError) as exc:
            logger.error("Invalid score fields in critic JSON: %s", exc)
            return None

        if not (0.0 <= score_a <= 10.0 and 0.0 <= score_b <= 10.0):
            logger.error("Score out of range: score_a=%s, score_b=%s", score_a, score_b)
            return None

        data["score_a"] = round(score_a, 3)
        data["score_b"] = round(score_b, 3)

        score_gap = data["score_a"] - data["score_b"]
        winner_from_scores = None
        if score_gap > 0:
            winner_from_scores = "A"
        elif score_gap < 0:
            winner_from_scores = "B"

        if winner_from_scores and data.get("winner") != winner_from_scores:
            logger.warning(
                "Winner/score mismatch from critic JSON; overriding winner %s -> %s",
                data.get("winner"),
                winner_from_scores,
            )
            data["winner"] = winner_from_scores

        return data

    def _salvage_score_payload(self, response: str) -> Optional[dict]:
        import re

        score_match = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', response)
        confidence_match = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', response)

        if not score_match or not confidence_match:
            return None

        reasoning = ""
        reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', response, flags=re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        logger.warning(
            "Score JSON was malformed; salvaging score/confidence without requiring reasoning"
        )
        return {
            "score": score_match.group(1),
            "confidence": confidence_match.group(1),
            "reasoning": reasoning,
        }

    def _extract_score_json(self, response: str) -> Optional[dict]:
        if not response:
            logger.error("Score response is empty")
            return None

        data = self._parse_json_candidates(response)
        if not data:
            data = self._parse_json_with_fallback(
                self._normalize_json_candidate(response)
            )

        if not data:
            data = self._salvage_score_payload(response)

        if not data:
            logger.error("Score JSON extraction and parsing failed")
            return None

        required_fields = ["score", "confidence"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            logger.error("Missing required score fields: %s", missing_fields)
            return None

        try:
            score = float(data["score"])
            confidence = float(data["confidence"])
        except (TypeError, ValueError) as exc:
            logger.error("Invalid score JSON field type: %s", exc)
            return None

        if not (0.0 <= score <= 10.0):
            logger.error("Score out of range: %s", score)
            return None
        if not (0.0 <= confidence <= 1.0):
            logger.error("Confidence out of range in score JSON: %s", confidence)
            return None

        data["score"] = round(score, 3)
        data["confidence"] = confidence
        reasoning = data.get("reasoning", "")
        if not isinstance(reasoning, str):
            reasoning = ""
        data["reasoning"] = reasoning
        if len(data["reasoning"]) > self.max_reasoning_chars:
            data["reasoning"] = data["reasoning"][:self.max_reasoning_chars]
            logger.warning(
                "Score reasoning truncated to %s characters",
                self.max_reasoning_chars,
            )

        logger.info(
            "Score JSON parsed successfully: score=%.2f, confidence=%.3f",
            data["score"],
            data["confidence"],
        )
        return data

    def _score_response_with_retry(
        self,
        prompt: str,
        capability: str,
        stage: str,
        max_retries: int,
    ) -> Optional[dict]:
        for attempt in range(max_retries):
            response = self._call_critic(prompt, max_retries=1)
            if not response:
                logger.warning(
                    "Score generation returned empty output: stage=%s attempt=%s/%s",
                    stage,
                    attempt + 1,
                    max_retries,
                )
                continue

            data = self._extract_score_json(response)
            if data:
                return data

            self._dump_raw_response(
                query="",
                capability=capability,
                prompt=prompt,
                response=response,
                attempt=attempt + 1,
                stage=f"{stage}_json_parse_failed",
            )
            logger.warning(
                "Score JSON parse failed: stage=%s attempt=%s/%s",
                stage,
                attempt + 1,
                max_retries,
            )

        return None

    def _break_score_tie_with_strict_judge(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
        max_retries: int = 2,
    ) -> Optional[dict]:
        prompt = self._build_strict_tiebreak_prompt(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=capability,
        )

        for attempt in range(max_retries):
            response = self._call_critic(prompt, max_retries=1)
            if not response:
                continue

            data = self._extract_and_fix_json_v2(response)
            if not data:
                self._dump_raw_response(
                    query=query,
                    capability=capability,
                    prompt=prompt,
                    response=response,
                    attempt=attempt + 1,
                    stage="strict_tiebreak_json_parse_failed",
                )
                continue

            if not self._validate_judgment_json(data):
                continue

            if abs(float(data["score_a"]) - float(data["score_b"])) < self.strict_tie_min_gap:
                logger.warning(
                    "Strict tiebreak still returned an insufficient gap: %.3f",
                    abs(float(data["score_a"]) - float(data["score_b"])),
                )
                continue

            logger.info(
                "Strict tiebreak succeeded: winner=%s, score_a=%.2f, score_b=%.2f",
                data["winner"],
                data["score_a"],
                data["score_b"],
            )
            return data

        return None

    def _has_usable_json_candidate(self, response: Optional[str]) -> bool:
        if not response:
            return False
        data = self._parse_json_candidates(response)
        return data is not None

    def _load_model(self):
        """加载Critic模型"""
        try:
            if self.use_transformers:
                # 使用WritingBench的CriticAgent（transformers + 4-bit量化）
                import sys
                from pathlib import Path
                
                # 添加WritingBench路径
                writingbench_path = Path(__file__).parent.parent.parent / "WritingBench-main"
                sys.path.insert(0, str(writingbench_path))
                
                from evaluator.critic_transformers import CriticAgent
                
                logger.info("使用WritingBench CriticAgent加载模型...")
                
                # 初始化CriticAgent
                self.critic_agent = CriticAgent(
                    system_prompt="You are an expert evaluator for comparing writing quality.",
                    model_path=self.critic_model_path
                )
                
                logger.info("Critic模型加载成功（CriticAgent + 4-bit量化）")
            else:
                # 使用vllm加载
                from vllm import LLM
                
                logger.info("使用vllm加载Critic模型...")
                
                self.model = LLM(
                    model=self.critic_model_path,
                    tensor_parallel_size=1
                )
                
                logger.info("Critic模型加载成功（vllm）")
                
        except Exception as e:
            logger.error(f"加载Critic模型失败: {e}")
            raise

    def _call_critic_transformers_direct(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_retries: int = 2,
    ) -> Optional[str]:
        if not self.critic_agent:
            return None

        try:
            import torch
        except Exception as exc:
            logger.error("torch unavailable for direct critic fallback: %s", exc)
            return None

        tokenizer = getattr(self.critic_agent, "tokenizer", None)
        model = getattr(self.critic_agent, "model", None)
        system_prompt = getattr(self.critic_agent, "system_prompt", "") or ""
        if tokenizer is None or model is None:
            logger.warning("Direct critic fallback skipped because tokenizer/model is unavailable")
            return None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(max_retries):
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = tokenizer(
                    [text],
                    return_tensors="pt",
                    max_length=4096,
                    truncation=True,
                ).to(model.device)

                generation_kwargs = {
                    "max_new_tokens": max_length,
                    "pad_token_id": tokenizer.eos_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "do_sample": False,
                }

                with torch.no_grad():
                    outputs = model.generate(**inputs, **generation_kwargs)

                generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
                response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                if response:
                    logger.info(
                        "Direct critic fallback succeeded on attempt %s with %s chars",
                        attempt + 1,
                        len(response),
                    )
                    return response

                logger.warning(
                    "Direct critic fallback produced empty output (attempt %s/%s)",
                    attempt + 1,
                    max_retries,
                )
            except Exception as exc:
                logger.warning(
                    "Direct critic fallback failed (attempt %s/%s): %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )

        return None
    
    def _call_critic(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_retries: int = 3
    ) -> Optional[str]:
        """
        调用Critic模型生成回答
        
        Args:
            prompt: 输入提示词
            max_length: 最大生成长度
            temperature: 温度参数
            top_p: top_p参数
            max_retries: 最大重试次数
            
        Returns:
            模型输出文本，失败返回None
        """
        if self.use_transformers and self.critic_agent:
            # 使用CriticAgent
            try:
                response, success = self.critic_agent.run(
                    prompt=prompt,
                    temperature=temperature,
                    top_p=top_p,
                    max_length=max_length,
                    max_try=max_retries,
                    success_check_fn=self._has_usable_json_candidate,
                )
                
                if success and response and response.strip():
                    return response
                else:
                    logger.warning("CriticAgent调用失败")
                    fallback_response = self._call_critic_transformers_direct(
                        prompt=prompt,
                        max_length=max_length,
                        temperature=temperature,
                        top_p=top_p,
                        max_retries=max(1, min(2, max_retries)),
                    )
                    if fallback_response and self._has_usable_json_candidate(fallback_response):
                        return fallback_response
                    return fallback_response
                    
            except Exception as e:
                logger.error(f"CriticAgent调用异常: {e}")
                return self._call_critic_transformers_direct(
                    prompt=prompt,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    max_retries=max(1, min(2, max_retries)),
                )
        else:
            # 使用vllm
            for attempt in range(max_retries):
                try:
                    from vllm import SamplingParams
                    
                    sampling_params = SamplingParams(
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_length
                    )
                    
                    messages = [{"role": "user", "content": prompt}]
                    response = self.model.chat(messages, sampling_params)
                    
                    return response[0].outputs[0].text
                        
                except Exception as e:
                    wait_time = 2 ** attempt
                    logger.warning(
                        f"Critic调用失败 (尝试 {attempt+1}/{max_retries}): {e}, "
                        f"等待 {wait_time}s 后重试"
                    )
                    
                    if attempt < max_retries - 1:
                        time.sleep(wait_time)
                    else:
                        logger.error("Critic调用失败，已达最大重试次数")
                        return None
    
    def _extract_json_by_regex(self, text: str) -> Optional[str]:
        """
        使用括号匹配算法提取最外层的 JSON 对象
        
        Args:
            text: 包含 JSON 的原始文本
            
        Returns:
            提取的 JSON 字符串，失败返回 None
        """
        if not text:
            return None
        
        # 查找第一个 {
        start_index = text.find('{')
        if start_index == -1:
            return None
        
        # 使用栈跟踪括号匹配
        bracket_count = 0
        in_string = False
        escape_next = False
        
        for i in range(start_index, len(text)):
            char = text[i]
            
            # 处理转义字符
            if escape_next:
                escape_next = False
                continue
            
            if char == '\\':
                escape_next = True
                continue
            
            # 处理字符串边界
            if char == '"':
                in_string = not in_string
                continue
            
            # 只在非字符串内计数括号
            if not in_string:
                if char == '{':
                    bracket_count += 1
                elif char == '}':
                    bracket_count -= 1
                    
                    # 找到匹配的结束括号
                    if bracket_count == 0:
                        json_str = text[start_index:i+1]
                        logger.info(f"成功提取 JSON，长度: {len(json_str)}")
                        return json_str
        
        logger.warning("未找到匹配的结束括号")
        return None
    
    def _preprocess_json_string(self, json_str: str) -> str:
        """
        预处理 JSON 字符串，修复常见格式错误
        
        Args:
            json_str: 原始 JSON 字符串
            
        Returns:
            预处理后的 JSON 字符串
        """
        import re
        
        # 移除 Markdown 代码块标记
        if json_str.startswith("```json"):
            json_str = json_str[7:]
        if json_str.startswith("```"):
            json_str = json_str[3:]
        if json_str.endswith("```"):
            json_str = json_str[:-3]
        json_str = json_str.strip()
        
        # 移除尾部逗号
        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        
        # 处理非法换行符（保留 \n 转义序列）
        json_str = re.sub(r'(?<!\\)\n', ' ', json_str)
        json_str = re.sub(r'(?<!\\)\r', '', json_str)
        
        return json_str
    
    def _parse_json_with_fallback(self, json_str: str) -> Optional[dict]:
        """
        尝试解析 JSON，失败时应用修复策略
        
        Args:
            json_str: JSON 字符串
            
        Returns:
            解析后的字典，失败返回 None
        """
        # 策略 1：直接解析
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
        
        # 策略 2：预处理后解析
        try:
            preprocessed = self._preprocess_json_string(json_str)
            result = json.loads(preprocessed)
            logger.info("JSON 预处理后解析成功")
            return result
        except json.JSONDecodeError as e:
            logger.error(f"所有解析策略均失败: {e}")
            return None
        except Exception as e:
            logger.error(f"解析异常: {e}")
            return None
    
    def _extract_and_fix_json(self, response: str) -> Optional[dict]:
        """
        从 Critic 响应中提取并修复 JSON（升级版）
        
        升级内容：
        1. 使用正则提取最外层 JSON
        2. 应用鲁棒预处理
        3. 多策略解析
        4. 严格验证必需字段（杜绝默认值）
        
        Args:
            response: Critic 模型的原始响应
            
        Returns:
            解析后的字典，失败返回 None
        """
        if not response:
            logger.error("Critic 响应为空")
            return None
        
        # 步骤 1：使用正则提取 JSON
        json_str = self._extract_json_by_regex(response)
        
        if not json_str:
            # 降级：尝试原始方法（移除代码块标记）
            logger.warning("正则提取失败，尝试降级方法")
            json_str = response.strip()
            if json_str.startswith("```json"):
                json_str = json_str[7:]
            if json_str.startswith("```"):
                json_str = json_str[3:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            json_str = json_str.strip()
        
        # 步骤 2：尝试解析（包含预处理和降级策略）
        data = self._parse_json_with_fallback(json_str)
        
        if not data:
            logger.error("JSON 提取和解析失败")
            return None
        
        # 步骤 3：严格验证必需字段（不使用默认值）
        required_fields = ["winner", "confidence", "reasoning"]
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            logger.error(f"缺少必需字段: {missing_fields}，拒绝使用默认值")
            return None
        
        # 步骤 4：验证字段类型和取值范围
        # 验证 winner
        if data["winner"] not in ["A", "B", "TIE"]:
            logger.error(f"winner 值无效: {data['winner']}，必须是 'A'、'B' 或 'TIE'")
            return None
        
        # 验证 confidence
        try:
            confidence = float(data["confidence"])
            if not (0.0 <= confidence <= 1.0):
                logger.error(f"confidence 超出范围: {confidence}，必须在 0.0 ~ 1.0 之间")
                return None
            data["confidence"] = confidence
        except (ValueError, TypeError) as e:
            logger.error(f"confidence 类型错误: {e}")
            return None
        
        # 验证 reasoning（必须是字符串）
        if not isinstance(data["reasoning"], str):
            logger.error(f"reasoning 类型错误，必须是字符串")
            return None
        
        # 限制 reasoning 长度
        if len(data["reasoning"]) > self.max_reasoning_chars:
            data["reasoning"] = data["reasoning"][:self.max_reasoning_chars]
            logger.warning(
                "reasoning 过长，已截断至 %s 字符",
                self.max_reasoning_chars,
            )
        
        logger.info(f"JSON 解析成功: winner={data['winner']}, confidence={data['confidence']:.3f}")
        return data
    
    def _extract_and_fix_json_v2(self, response: str) -> Optional[dict]:
        if not response:
            logger.error("Critic response is empty")
            return None

        data = self._parse_json_candidates(response)
        if not data:
            data = self._parse_json_with_fallback(
                self._normalize_json_candidate(response)
            )

        if not data:
            logger.error("JSON extraction and parsing failed")
            return None

        required_fields = ["score_a", "score_b", "winner", "confidence", "reasoning"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            logger.error("Missing required critic fields: %s", missing_fields)
            return None

        data = self._normalize_score_based_fields(data)
        if not data:
            return None

        if data["winner"] not in ["A", "B", "TIE"]:
            logger.error("Invalid winner value: %s", data["winner"])
            return None

        try:
            confidence = float(data["confidence"])
        except (ValueError, TypeError) as e:
            logger.error("Confidence type error: %s", e)
            return None

        if not (0.0 <= confidence <= 1.0):
            logger.error("Confidence out of range: %s", confidence)
            return None
        data["confidence"] = confidence

        if not isinstance(data["reasoning"], str):
            logger.error("Reasoning must be a string")
            return None

        if len(data["reasoning"]) > self.max_reasoning_chars:
            data["reasoning"] = data["reasoning"][:self.max_reasoning_chars]
            logger.warning(
                "Reasoning truncated to %s characters",
                self.max_reasoning_chars,
            )

        logger.info(
            "JSON v2 parsed successfully: winner=%s, confidence=%.3f, score_a=%.2f, score_b=%.2f",
            data["winner"],
            data["confidence"],
            data["score_a"],
            data["score_b"],
        )
        return data

    def _force_non_tie_judgment(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
        max_retries: int = 2,
    ) -> Optional[dict]:
        prompt = self._build_forced_choice_prompt(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=capability,
        )

        for attempt in range(max_retries):
            forced_response = self._call_critic(prompt, max_retries=1)
            if not forced_response:
                continue

            data = self._extract_and_fix_json_v2(forced_response)
            if data and data.get("winner") in ["A", "B"]:
                logger.info(
                    "Forced-choice retry succeeded: capability=%s, winner=%s",
                    capability,
                    data["winner"],
                )
                return data

            logger.warning(
                "Forced-choice retry did not yield a valid winner (attempt %s/%s)",
                attempt + 1,
                max_retries,
            )

        return None

    def _validate_judgment_json(self, judgment_data: dict) -> bool:
        """
        验证判断结果（使用简化的新协议）
        
        Args:
            judgment_data: 解析后的判断数据字典
            
        Returns:
            是否有效
        """
        try:
            # 检查核心必需字段（先分别评分，再比较）
            required_fields = ["score_a", "score_b", "winner", "confidence", "reasoning"]
            missing_fields = [field for field in required_fields if field not in judgment_data]
            
            if missing_fields:
                logger.warning(f"缺少必需字段: {missing_fields}")
                return False
            
            winner = judgment_data["winner"]
            confidence = float(judgment_data["confidence"])
            score_a = float(judgment_data["score_a"])
            score_b = float(judgment_data["score_b"])
            
            # 检查 winner 值
            valid_winners = ["A", "B"] if self.force_winner else ["A", "B", "TIE"]
            if winner not in valid_winners:
                logger.warning(f"winner 值无效: {winner}")
                return False

            # 检查 score 范围
            if not (0.0 <= score_a <= 10.0 and 0.0 <= score_b <= 10.0):
                logger.warning(f"score 超出范围: score_a={score_a}, score_b={score_b}")
                return False
            
            # 检查 confidence 范围
            if not (0 <= confidence <= 1):
                logger.warning(f"confidence 超出范围: {confidence}")
                return False
            
            # 检查 reasoning 类型
            if not isinstance(judgment_data["reasoning"], str):
                logger.warning(f"reasoning 类型错误")
                return False

            # winner 必须与分数排序一致
            if score_a > score_b and winner != "A":
                logger.warning("winner/score 不一致: score_a > score_b but winner != A")
                return False
            if score_b > score_a and winner != "B":
                logger.warning("winner/score 不一致: score_b > score_a but winner != B")
                return False
            if score_a == score_b and winner in {"A", "B"}:
                logger.warning("winner/score 不一致: equal scores cannot declare a hard winner")
                return False
            
            return True
            
        except Exception as e:
            logger.warning(f"验证失败: {e}")
            return False
    
    def evaluate_pair(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
        max_retries: int = 3
    ) -> Optional[PairwiseJudgment]:
        """
        评估两个Response的相对质量（单向评估）
        
        Args:
            query: 原始Query
            response_a: 模型A的回答
            response_b: 模型B的回答
            capability: 评估的能力维度
            max_retries: 最大重试次数
            
        Returns:
            PairwiseJudgment对象，失败返回None
        """
        prompt_a = self._build_score_a_prompt(
            response_a=response_a,
            capability=capability,
        )
        score_a_data = self._score_response_with_retry(
            prompt=prompt_a,
            capability=capability,
            stage="score_a",
            max_retries=max_retries,
        )
        if not score_a_data:
            logger.error("Critic score-A stage failed: capability=%s", capability)
            return None

        prompt_b = self._build_score_b_prompt(
            response_b=response_b,
            capability=capability,
        )
        score_b_data = self._score_response_with_retry(
            prompt=prompt_b,
            capability=capability,
            stage="score_b",
            max_retries=max_retries,
        )
        if not score_b_data:
            logger.error("Critic score-B stage failed: capability=%s", capability)
            return None

        try:
            score_a = float(score_a_data["score"])
            score_b = float(score_b_data["score"])
            confidence_a = float(score_a_data["confidence"])
            confidence_b = float(score_b_data["confidence"])
            score_gap = score_a - score_b

            if abs(score_gap) < 1e-9:
                strict_data = self._break_score_tie_with_strict_judge(
                    query=query,
                    response_a=response_a,
                    response_b=response_b,
                    capability=capability,
                    max_retries=max_retries,
                )
                if strict_data is not None:
                    score_a = float(strict_data["score_a"])
                    score_b = float(strict_data["score_b"])
                    score_gap = score_a - score_b
                    final_confidence = float(strict_data["confidence"])
                    reasoning = strict_data["reasoning"][:self.max_reasoning_chars]
                else:
                    final_confidence = (confidence_a + confidence_b) / 2.0
                    reasoning = (
                        f"A_score={score_a:.2f}; B_score={score_b:.2f}. "
                        f"A_reason={score_a_data['reasoning']} "
                        f"B_reason={score_b_data['reasoning']}"
                    )[:self.max_reasoning_chars]
            else:
                final_confidence = (confidence_a + confidence_b) / 2.0
                reasoning = (
                    f"A_score={score_a:.2f}; B_score={score_b:.2f}. "
                    f"A_reason={score_a_data['reasoning']} "
                    f"B_reason={score_b_data['reasoning']}"
                )[:self.max_reasoning_chars]

            if score_gap > 0:
                winner = "A"
            elif score_gap < 0:
                winner = "B"
            else:
                winner = "TIE"

            normalized_gap = max(-1.0, min(1.0, score_gap / 10.0))
            preference_prob = 0.5 + (normalized_gap * 0.5)
            preference_prob = max(0.0, min(1.0, preference_prob))

            judgment = PairwiseJudgment(
                preference_prob=preference_prob,
                score_a=score_a,
                score_b=score_b,
                confidence=final_confidence,
                winner=winner,
                defect_labels_a=[],
                defect_labels_b=[],
                reasoning=reasoning,
                tie_type=None,
                insufficient_info=False,
            )

            logger.info(
                "Critic score-first evaluation succeeded: capability=%s, winner=%s, score_a=%.2f, score_b=%.2f, confidence=%.3f, preference_prob=%.3f",
                capability,
                judgment.winner,
                score_a,
                score_b,
                judgment.confidence,
                judgment.preference_prob,
            )
            return judgment

        except Exception as e:
            logger.error("Failed to build score-first judgment: %s", e)
            return None
    
    def evaluate_pair_bidirectional(
        self,
        query: str,
        response_a: str,
        response_b: str,
        capability: str,
        max_retries: int = 3
    ) -> Optional[Dict[str, Any]]:
        """
        双向评估两个Response，消除位置偏见
        
        执行两次判定:
        1. Critic(Q, A, B) → judgment_ab
        2. Critic(Q, B, A) → judgment_ba
        
        然后合议结果，计算最终的置信度权重
        
        Args:
            query: 原始Query
            response_a: 模型A的回答
            response_b: 模型B的回答
            capability: 评估的能力维度
            max_retries: 最大重试次数
            
        Returns:
            包含双向判定结果的字典，失败返回None
            {
                'judgment_ab': PairwiseJudgment,  # A在前的判定
                'judgment_ba': PairwiseJudgment,  # B在前的判定
                'is_consistent': bool,  # 两次判定是否一致
                'final_winner': str,  # 最终胜者 ('A', 'B', 'TIE', 'INCONSISTENT')
                'final_preference_prob': float,  # 合议后的偏好概率
                'final_confidence': float,  # 合议后的置信度
                'entropy': float,  # 信息熵
                'confidence_weight': float  # 置信度权重 ∈ [0, 1]
            }
        """
        logger.info(f"开始双向评估: capability={capability}")
        
        # 第一次判定: A在前，B在后
        judgment_ab = self.evaluate_pair(
            query=query,
            response_a=response_a,
            response_b=response_b,
            capability=capability,
            max_retries=max_retries
        )
        
        if not judgment_ab:
            logger.error("第一次判定失败")
            return None
        
        # 第二次判定: B在前，A在后
        judgment_ba = self.evaluate_pair(
            query=query,
            response_a=response_b,  # 交换位置
            response_b=response_a,
            capability=capability,
            max_retries=max_retries
        )
        
        if not judgment_ba:
            logger.error("第二次判定失败")
            return None
        
        # 合议结果
        result = self._reconcile_bidirectional_judgments(
            judgment_ab, judgment_ba
        )
        
        logger.info(
            f"双向评估完成: is_consistent={result['is_consistent']}, "
            f"final_winner={result['final_winner']}, "
            f"confidence_weight={result['confidence_weight']:.3f}"
        )
        
        return result
    
    def _reconcile_bidirectional_judgments(
        self,
        judgment_ab: PairwiseJudgment,
        judgment_ba: PairwiseJudgment
    ) -> Dict[str, Any]:
        """
        合议两次双向判定的结果
        
        Args:
            judgment_ab: A在前的判定
            judgment_ba: B在前的判定（需要反转）
            
        Returns:
            合议结果字典
        """
        # 反转judgment_ba的偏好概率（因为B在前）
        # judgment_ba.preference_prob 表示 P(B > A)
        # 我们需要 P(A > B) = 1 - P(B > A)
        prob_a_wins_from_ba = 1.0 - judgment_ba.preference_prob
        
        # 检查一致性
        # 如果两次判定的winner一致，则认为一致
        winner_ab = judgment_ab.winner
        winner_ba = judgment_ba.winner
        
        # 反转judgment_ba的winner
        if winner_ba == "A":
            winner_ba_reversed = "B"
        elif winner_ba == "B":
            winner_ba_reversed = "A"
        else:
            winner_ba_reversed = "TIE"

        non_tie_winners = {winner for winner in [winner_ab, winner_ba_reversed] if winner in {"A", "B"}}
        has_decisive_observation = bool(
            (judgment_ab.winner in {"A", "B"}) or (judgment_ba.winner in {"A", "B"})
        )
        is_soft_tie_case = (
            "TIE" in {winner_ab, winner_ba_reversed}
            and len(non_tie_winners) == 1
        )
        is_consistent = (winner_ab == winner_ba_reversed) or is_soft_tie_case
        
        # 计算最终偏好概率（两次判定的平均）
        final_preference_prob = (
            judgment_ab.preference_prob + prob_a_wins_from_ba
        ) / 2.0
        
        # 计算最终置信度（两次判定的平均）
        # 注意：由于 evaluate_pair 已经确保 confidence 必须存在，这里不需要默认值
        final_confidence = (judgment_ab.confidence + judgment_ba.confidence) / 2.0
        
        if is_soft_tie_case:
            decisive_winner = next(iter(non_tie_winners))
            if winner_ab == decisive_winner:
                final_preference_prob = judgment_ab.preference_prob
                final_confidence = float(judgment_ab.confidence)
            else:
                final_preference_prob = prob_a_wins_from_ba
                final_confidence = float(judgment_ba.confidence)

        # 如果不一致，降低置信度
        if not is_consistent:
            final_confidence *= 0.5  # 不一致时置信度减半
            logger.warning(
                f"双向判定不一致: ab={winner_ab}, ba={winner_ba_reversed}"
            )
        
        # 计算信息熵（基于最终偏好概率）
        entropy = self._calculate_entropy(final_preference_prob)
        
        # 转换为置信度权重
        confidence_weight = self._entropy_to_confidence_weight(
            entropy, final_confidence
        )
        
        # 确定最终胜者
        # v2 aggressive mode: once bidirectional judgments are consistent,
        # any non-zero aggregate advantage is treated as a decisive win.
        if not is_consistent:
            final_winner = "INCONSISTENT"
        elif is_soft_tie_case:
            final_winner = next(iter(non_tie_winners))
        elif final_preference_prob > 0.5:
            final_winner = "A"
        elif final_preference_prob < 0.5:
            final_winner = "B"
        else:
            final_winner = "TIE"
        
        return {
            'judgment_ab': judgment_ab,
            'judgment_ba': judgment_ba,
            'is_consistent': is_consistent,
            'final_winner': final_winner,
            'final_preference_prob': final_preference_prob,
            'final_confidence': final_confidence,
            'entropy': entropy,
            'confidence_weight': confidence_weight,
            'has_decisive_observation': has_decisive_observation,
            'is_soft_tie_case': is_soft_tie_case,
        }
    
    def _calculate_entropy(self, preference_prob: float) -> float:
        """
        计算Shannon信息熵
        
        H = -Σ p*log(p)
        
        对于二元分布: H = -p*log(p) - (1-p)*log(1-p)
        
        Args:
            preference_prob: 偏好概率 P(A > B)
            
        Returns:
            信息熵（nats，使用自然对数）
        """
        import math
        
        p = preference_prob
        q = 1.0 - p
        
        # 避免log(0)
        epsilon = 1e-10
        p = max(epsilon, min(1.0 - epsilon, p))
        q = max(epsilon, min(1.0 - epsilon, q))
        
        entropy = -(p * math.log(p) + q * math.log(q))
        
        return entropy
    
    def _entropy_to_confidence_weight(
        self,
        entropy: float,
        base_confidence: float
    ) -> float:
        """
        将信息熵转换为置信度权重
        
        熵越低，置信度越高
        
        Args:
            entropy: 信息熵
            base_confidence: 基础置信度（来自Critic）
            
        Returns:
            置信度权重 ∈ [0, 1]
        """
        import math
        
        # 二元分布的最大熵
        max_entropy = math.log(2)  # ln(2) ≈ 0.693
        
        # 归一化熵到[0, 1]
        normalized_entropy = entropy / max_entropy
        
        # 熵越低，置信度越高
        entropy_confidence = 1.0 - normalized_entropy
        
        # 结合基础置信度
        # 使用几何平均
        confidence_weight = math.sqrt(entropy_confidence * base_confidence)
        
        # 确保在[0, 1]范围内
        confidence_weight = max(0.0, min(1.0, confidence_weight))
        
        return confidence_weight


from dynamic_llm_judge import DynamicLLMJudge as CriticEvaluator
