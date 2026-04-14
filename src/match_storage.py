"""
Storage helpers for PairRank-Bench v2 match history.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from database_manager import DatabaseManager
from models import MatchResult, MatchOutcome, Query

logger = logging.getLogger(__name__)

JUDGE_ARTIFACT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS judge_rubrics (
    rubric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    judgment_side TEXT NOT NULL,
    criterion_index INTEGER NOT NULL,
    criterion TEXT NOT NULL,
    weight REAL NOT NULL,
    focus TEXT,
    fatal_flaw_check TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, judgment_side, criterion_index)
);

CREATE TABLE IF NOT EXISTS judge_pointwise_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    judgment_side TEXT NOT NULL,
    candidate_side TEXT NOT NULL,
    criterion_index INTEGER NOT NULL,
    criterion TEXT NOT NULL,
    score REAL NOT NULL,
    evidence TEXT,
    strengths TEXT,
    weaknesses TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, judgment_side, candidate_side, criterion_index)
);

CREATE TABLE IF NOT EXISTS judge_feature_alignments (
    alignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    judgment_side TEXT NOT NULL,
    criterion_index INTEGER NOT NULL,
    criterion TEXT NOT NULL,
    a_core_advantage TEXT,
    b_core_advantage TEXT,
    closer_to_requirement TEXT,
    why TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, judgment_side, criterion_index)
);

CREATE TABLE IF NOT EXISTS judge_penalties (
    penalty_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    judgment_side TEXT NOT NULL,
    candidate_side TEXT NOT NULL,
    penalty_index INTEGER NOT NULL,
    penalty_type TEXT NOT NULL,
    found BOOLEAN NOT NULL,
    details TEXT,
    severity TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, judgment_side, candidate_side, penalty_index)
);

CREATE TABLE IF NOT EXISTS judge_criterion_assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    judgment_side TEXT NOT NULL,
    criterion_index INTEGER NOT NULL,
    criterion TEXT NOT NULL,
    analysis_a TEXT,
    analysis_b TEXT,
    edge TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(match_id, judgment_side, criterion_index)
);
"""


class MatchStorage:
    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.response_root = Path(__file__).resolve().parents[1] / "data" / "responses"
        self._ensure_judge_artifact_schema()

    def _ensure_judge_artifact_schema(self) -> None:
        try:
            with self.db_manager.transaction() as conn:
                conn.executescript(JUDGE_ARTIFACT_SCHEMA_SQL)
        except Exception as exc:
            logger.error("Failed to ensure judge artifact schema: %s", exc)
            raise

    def _get_table_columns(self, table_name: str) -> set:
        return {
            item["name"]
            for item in self.db_manager.get_table_info(table_name)
        }

    def sync_query_metadata(self, queries: List[Query]) -> int:
        query = """
            INSERT OR REPLACE INTO query_metadata (
                query_id, query_text, capability_mask_json, domain_tags_json,
                language_tags_json, annotations_json, needs_review, review_reason,
                domain1, domain2, lang, checklist_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = [
            (
                item.query_id,
                item.text,
                json.dumps(item.capability_mask, ensure_ascii=False),
                json.dumps(item.domain_tags, ensure_ascii=False),
                json.dumps(item.language_tags, ensure_ascii=False),
                json.dumps(item.annotations, ensure_ascii=False),
                item.needs_review,
                item.review_reason,
                item.domain1,
                item.domain2,
                item.lang,
                json.dumps(item.checklist, ensure_ascii=False),
            )
            for item in queries
        ]
        if not params:
            return 0
        return self.db_manager.execute_many(query, params)

    def save(self, match_result: MatchResult) -> bool:
        try:
            with self.db_manager.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO matches (
                        match_id, model_a, model_b, query_id, sampled_dimension,
                        outcome, final_winner, final_preference_prob, final_confidence,
                        entropy, confidence_weight, is_consistent, used_for_mle,
                        decision_reason, capability_mask_json, domain_tags_json,
                        language_tags_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_result.match_id,
                        match_result.model_a,
                        match_result.model_b,
                        match_result.query_id,
                        match_result.sampled_dimension,
                        match_result.outcome.value,
                        match_result.final_winner,
                        match_result.final_preference_prob,
                        match_result.final_confidence,
                        match_result.entropy,
                        match_result.confidence_weight,
                        match_result.is_consistent,
                        match_result.used_for_mle,
                        match_result.decision_reason,
                        json.dumps(match_result.active_dimensions, ensure_ascii=False),
                        json.dumps(match_result.query.domain_tags, ensure_ascii=False),
                        json.dumps(match_result.query.language_tags, ensure_ascii=False),
                        match_result.timestamp.isoformat(),
                    ),
                )

                conn.execute(
                    """
                    INSERT INTO bidirectional_judgments (
                        match_id, judgment_ab_json, judgment_ba_json,
                        is_consistent, final_winner, final_preference_prob,
                        final_confidence, entropy, confidence_weight, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match_result.match_id,
                        json.dumps(self._judgment_to_dict(match_result.judgment_ab), ensure_ascii=False),
                        json.dumps(self._judgment_to_dict(match_result.judgment_ba), ensure_ascii=False),
                        match_result.is_consistent,
                        match_result.final_winner,
                        match_result.final_preference_prob,
                        match_result.final_confidence,
                        match_result.entropy,
                        match_result.confidence_weight,
                        match_result.timestamp.isoformat(),
                    ),
                )
                self._insert_judge_artifacts(
                    conn,
                    match_result.match_id,
                    "ab",
                    self._judgment_to_dict(match_result.judgment_ab),
                    match_result.timestamp.isoformat(),
                )
                self._insert_judge_artifacts(
                    conn,
                    match_result.match_id,
                    "ba",
                    self._judgment_to_dict(match_result.judgment_ba),
                    match_result.timestamp.isoformat(),
                )

                dimension_records = self._build_dimension_records(match_result)
                conn.executemany(
                    """
                    INSERT INTO dimension_match_records (
                        match_id, dimension, model_a, model_b, model_pos1, model_pos2,
                        raw_winner, result, winner, loser,
                        weight, preference_prob, confidence, entropy, is_consistent,
                        used_for_mle, query_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    dimension_records,
                )
                if match_result.outcome == MatchOutcome.TIE:
                    self._insert_manual_review_queue_entry(conn, match_result)
            return True
        except Exception as exc:
            logger.error("Failed to persist match %s: %s", match_result.match_id, exc)
            return False

    def _judgment_to_dict(self, judgment) -> Dict:
        return {
            "preference_prob": judgment.preference_prob,
            "score_a": judgment.score_a,
            "score_b": judgment.score_b,
            "rubric": judgment.rubric,
            "criterion_assessments": judgment.criterion_assessments,
            "pointwise_evaluation": judgment.pointwise_evaluation,
            "feature_alignment": judgment.feature_alignment,
            "penalty_assessment": judgment.penalty_assessment,
            "reasoning": judgment.reasoning,
            "confidence": judgment.confidence,
            "winner": judgment.winner,
            "tie_type": judgment.tie_type,
            "defect_labels_a": judgment.defect_labels_a,
            "defect_labels_b": judgment.defect_labels_b,
            "insufficient_info": judgment.insufficient_info,
        }

    def _insert_judge_artifacts(
        self,
        conn,
        match_id: str,
        judgment_side: str,
        judgment_payload: Dict[str, Any],
        created_at: str,
    ) -> int:
        rubric = judgment_payload.get("rubric", []) or []
        pointwise = judgment_payload.get("pointwise_evaluation", {}) or {}
        feature_alignment = judgment_payload.get("feature_alignment", []) or []
        penalty_assessment = judgment_payload.get("penalty_assessment", {}) or {}
        criterion_assessments = judgment_payload.get("criterion_assessments", []) or []
        inserted_rows = 0

        rubric_rows = []
        for idx, item in enumerate(rubric, start=1):
            rubric_rows.append(
                (
                    match_id,
                    judgment_side,
                    idx,
                    str(item.get("criterion", "")).strip(),
                    float(item.get("weight", 0.0) or 0.0),
                    str(item.get("focus", "")).strip(),
                    str(item.get("fatal_flaw_check", "")).strip(),
                    created_at,
                )
            )
        if rubric_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO judge_rubrics (
                    match_id, judgment_side, criterion_index, criterion,
                    weight, focus, fatal_flaw_check, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rubric_rows,
            )
            inserted_rows += len(rubric_rows)

        pointwise_rows = []
        for candidate_side in ["A", "B"]:
            for idx, item in enumerate(pointwise.get(candidate_side, []) or [], start=1):
                pointwise_rows.append(
                    (
                        match_id,
                        judgment_side,
                        candidate_side,
                        idx,
                        str(item.get("criterion", "")).strip(),
                        float(item.get("score", 0.0) or 0.0),
                        str(item.get("evidence", "")).strip(),
                        str(item.get("strengths", "")).strip(),
                        str(item.get("weaknesses", "")).strip(),
                        created_at,
                    )
                )
        if pointwise_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO judge_pointwise_items (
                    match_id, judgment_side, candidate_side, criterion_index,
                    criterion, score, evidence, strengths, weaknesses, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                pointwise_rows,
            )
            inserted_rows += len(pointwise_rows)

        alignment_rows = []
        for idx, item in enumerate(feature_alignment, start=1):
            alignment_rows.append(
                (
                    match_id,
                    judgment_side,
                    idx,
                    str(item.get("criterion", "")).strip(),
                    str(item.get("a_core_advantage", "")).strip(),
                    str(item.get("b_core_advantage", "")).strip(),
                    str(item.get("closer_to_requirement", "")).strip(),
                    str(item.get("why", "")).strip(),
                    created_at,
                )
            )
        if alignment_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO judge_feature_alignments (
                    match_id, judgment_side, criterion_index, criterion,
                    a_core_advantage, b_core_advantage, closer_to_requirement,
                    why, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                alignment_rows,
            )
            inserted_rows += len(alignment_rows)

        penalty_rows = []
        for candidate_side in ["A", "B"]:
            for idx, item in enumerate(penalty_assessment.get(candidate_side, []) or [], start=1):
                penalty_rows.append(
                    (
                        match_id,
                        judgment_side,
                        candidate_side,
                        idx,
                        str(item.get("penalty_type", "")).strip(),
                        bool(item.get("found", False)),
                        str(item.get("details", "")).strip(),
                        str(item.get("severity", "")).strip(),
                        created_at,
                    )
                )
        if penalty_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO judge_penalties (
                    match_id, judgment_side, candidate_side, penalty_index,
                    penalty_type, found, details, severity, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                penalty_rows,
            )
            inserted_rows += len(penalty_rows)

        assessment_rows = []
        for idx, item in enumerate(criterion_assessments, start=1):
            assessment_rows.append(
                (
                    match_id,
                    judgment_side,
                    idx,
                    str(item.get("criterion", "")).strip(),
                    str(item.get("analysis_a", "")).strip(),
                    str(item.get("analysis_b", "")).strip(),
                    str(item.get("edge", "")).strip(),
                    created_at,
                )
            )
        if assessment_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO judge_criterion_assessments (
                    match_id, judgment_side, criterion_index, criterion,
                    analysis_a, analysis_b, edge, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                assessment_rows,
            )
            inserted_rows += len(assessment_rows)
        return inserted_rows

    def _build_dimension_records(self, match_result: MatchResult) -> List[tuple]:
        observation_specs = [
            {
                "model_pos1": match_result.model_a,
                "model_pos2": match_result.model_b,
                "judgment": match_result.judgment_ab,
            },
            {
                "model_pos1": match_result.model_b,
                "model_pos2": match_result.model_a,
                "judgment": match_result.judgment_ba,
            },
        ]

        records: List[tuple] = []
        for dimension in match_result.active_dimensions:
            for observation in observation_specs:
                raw_winner = observation["judgment"].winner or "TIE"
                if raw_winner == "A":
                    winner = observation["model_pos1"]
                    loser = observation["model_pos2"]
                elif raw_winner == "B":
                    winner = observation["model_pos2"]
                    loser = observation["model_pos1"]
                else:
                    winner = None
                    loser = None

                if winner == match_result.model_a:
                    result = "a_win"
                elif winner == match_result.model_b:
                    result = "b_win"
                else:
                    result = "tie"

                observation_weight = float(observation["judgment"].confidence or 0.5)
                records.append(
                    (
                        match_result.match_id,
                        dimension,
                        match_result.model_a,
                        match_result.model_b,
                        observation["model_pos1"],
                        observation["model_pos2"],
                        raw_winner,
                        result,
                        winner,
                        loser,
                        observation_weight,
                        observation["judgment"].preference_prob,
                        float(observation["judgment"].confidence or 0.5),
                        match_result.entropy,
                        match_result.is_consistent,
                        raw_winner in {"A", "B"},
                        match_result.query_id,
                        match_result.timestamp.isoformat(),
                    )
                )

        return records

    def _get_response_cache_path(self, model_name: str, query_id: int) -> str:
        preferred = self.response_root / "by_query" / f"query_{int(query_id):04d}" / f"{model_name}.json"
        if preferred.exists():
            return str(preferred.resolve())
        legacy = self.response_root / model_name / f"{query_id}.jsonl"
        return str(legacy.resolve())

    def _load_cached_response_text(self, model_name: str, query_id: int) -> str:
        candidate_paths = [
            self.response_root / "by_query" / f"query_{int(query_id):04d}" / f"{model_name}.json",
            self.response_root / model_name / f"{query_id}.jsonl",
        ]
        for path in candidate_paths:
            if not path.exists():
                continue
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                return str(payload.get("content", ""))
            except Exception as exc:
                logger.warning("Failed to load cached response %s/%s from %s: %s", model_name, query_id, path, exc)
        return ""

    def _insert_manual_review_queue_entry(self, conn, match_result: MatchResult) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO manual_review_queue (
                match_id, query_id, sampled_dimension, active_dimensions_json,
                model_a, model_b, query_text, response_a_text, response_b_text,
                response_a_path, response_b_path, original_outcome,
                original_decision_reason, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                match_result.match_id,
                match_result.query_id,
                match_result.sampled_dimension,
                json.dumps(match_result.active_dimensions, ensure_ascii=False),
                match_result.model_a,
                match_result.model_b,
                match_result.query.text,
                match_result.response_a.content,
                match_result.response_b.content,
                self._get_response_cache_path(match_result.model_a, match_result.query_id),
                self._get_response_cache_path(match_result.model_b, match_result.query_id),
                match_result.outcome.value,
                match_result.decision_reason,
                match_result.timestamp.isoformat(),
                match_result.timestamp.isoformat(),
            ),
        )

    def backfill_manual_review_queue(self) -> int:
        match_columns = self._get_table_columns("matches")
        sampled_dimension_expr = (
            "m.sampled_dimension"
            if "sampled_dimension" in match_columns
            else "m.capability"
        )
        active_dimensions_expr = (
            "m.capability_mask_json"
            if "capability_mask_json" in match_columns
            else "''"
        )
        decision_reason_expr = (
            "m.decision_reason"
            if "decision_reason" in match_columns
            else "'legacy_tie_match'"
        )

        rows = self.db_manager.execute_query(
            f"""
            SELECT
                m.match_id,
                m.query_id,
                {sampled_dimension_expr} AS sampled_dimension,
                {active_dimensions_expr} AS active_dimensions_json,
                m.model_a,
                m.model_b,
                m.outcome,
                {decision_reason_expr} AS decision_reason,
                q.query_text
            FROM matches m
            LEFT JOIN manual_review_queue mrq ON mrq.match_id = m.match_id
            LEFT JOIN query_metadata q ON q.query_id = m.query_id
            WHERE m.outcome = 'tie' AND mrq.match_id IS NULL
            ORDER BY m.created_at ASC
            """
        )
        if not rows:
            return 0

        params = []
        for row in rows:
            query_text = row["query_text"] or ""
            active_dimensions_json = row["active_dimensions_json"] or json.dumps(
                [row["sampled_dimension"]],
                ensure_ascii=False,
            )
            params.append(
                (
                    row["match_id"],
                    int(row["query_id"]),
                    row["sampled_dimension"],
                    active_dimensions_json,
                    row["model_a"],
                    row["model_b"],
                    query_text,
                    self._load_cached_response_text(row["model_a"], int(row["query_id"])),
                    self._load_cached_response_text(row["model_b"], int(row["query_id"])),
                    self._get_response_cache_path(row["model_a"], int(row["query_id"])),
                    self._get_response_cache_path(row["model_b"], int(row["query_id"])),
                    row["outcome"],
                    row["decision_reason"],
                )
            )

        return self.db_manager.execute_many(
            """
            INSERT OR IGNORE INTO manual_review_queue (
                match_id, query_id, sampled_dimension, active_dimensions_json,
                model_a, model_b, query_text, response_a_text, response_b_text,
                response_a_path, response_b_path, original_outcome,
                original_decision_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )

    def backfill_judge_artifacts(self, limit: Optional[int] = None) -> int:
        query = """
            SELECT
                bj.match_id,
                bj.judgment_ab_json,
                bj.judgment_ba_json,
                COALESCE(m.created_at, bj.created_at, CURRENT_TIMESTAMP) AS created_at
            FROM bidirectional_judgments bj
            LEFT JOIN matches m ON m.match_id = bj.match_id
            WHERE
                NOT EXISTS (
                    SELECT 1 FROM judge_rubrics jr
                    WHERE jr.match_id = bj.match_id AND jr.judgment_side = 'ab'
                )
                OR NOT EXISTS (
                    SELECT 1 FROM judge_rubrics jr
                    WHERE jr.match_id = bj.match_id AND jr.judgment_side = 'ba'
                )
            ORDER BY bj.created_at ASC
        """
        params: List[Any] = []
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self.db_manager.execute_query(query, tuple(params))
        if not rows:
            return 0

        restored = 0
        with self.db_manager.transaction() as conn:
            for row in rows:
                try:
                    judgment_ab = json.loads(row["judgment_ab_json"] or "{}")
                    judgment_ba = json.loads(row["judgment_ba_json"] or "{}")
                except Exception as exc:
                    logger.warning("Failed to parse stored judgment JSON for %s: %s", row["match_id"], exc)
                    continue
                created_at = str(row["created_at"])
                inserted_count = 0
                inserted_count += self._insert_judge_artifacts(conn, row["match_id"], "ab", judgment_ab, created_at)
                inserted_count += self._insert_judge_artifacts(conn, row["match_id"], "ba", judgment_ba, created_at)
                if inserted_count > 0:
                    restored += 1
        return restored

    def get_judge_artifacts(self, match_id: str) -> Dict[str, Any]:
        rubric_rows = self.db_manager.execute_query(
            """
            SELECT judgment_side, criterion_index, criterion, weight, focus, fatal_flaw_check
            FROM judge_rubrics
            WHERE match_id = ?
            ORDER BY judgment_side ASC, criterion_index ASC
            """,
            (match_id,),
        )
        pointwise_rows = self.db_manager.execute_query(
            """
            SELECT judgment_side, candidate_side, criterion_index, criterion,
                   score, evidence, strengths, weaknesses
            FROM judge_pointwise_items
            WHERE match_id = ?
            ORDER BY judgment_side ASC, candidate_side ASC, criterion_index ASC
            """,
            (match_id,),
        )
        alignment_rows = self.db_manager.execute_query(
            """
            SELECT judgment_side, criterion_index, criterion,
                   a_core_advantage, b_core_advantage, closer_to_requirement, why
            FROM judge_feature_alignments
            WHERE match_id = ?
            ORDER BY judgment_side ASC, criterion_index ASC
            """,
            (match_id,),
        )
        penalty_rows = self.db_manager.execute_query(
            """
            SELECT judgment_side, candidate_side, penalty_index,
                   penalty_type, found, details, severity
            FROM judge_penalties
            WHERE match_id = ?
            ORDER BY judgment_side ASC, candidate_side ASC, penalty_index ASC
            """,
            (match_id,),
        )
        assessment_rows = self.db_manager.execute_query(
            """
            SELECT judgment_side, criterion_index, criterion, analysis_a, analysis_b, edge
            FROM judge_criterion_assessments
            WHERE match_id = ?
            ORDER BY judgment_side ASC, criterion_index ASC
            """,
            (match_id,),
        )

        artifacts: Dict[str, Any] = {
            "ab": {
                "rubric": [],
                "pointwise_evaluation": {"A": [], "B": []},
                "feature_alignment": [],
                "penalty_assessment": {"A": [], "B": []},
                "criterion_assessments": [],
            },
            "ba": {
                "rubric": [],
                "pointwise_evaluation": {"A": [], "B": []},
                "feature_alignment": [],
                "penalty_assessment": {"A": [], "B": []},
                "criterion_assessments": [],
            },
        }

        for row in rubric_rows:
            side = str(row["judgment_side"])
            artifacts.setdefault(side, {}).setdefault("rubric", []).append(
                {
                    "criterion": row["criterion"],
                    "weight": row["weight"],
                    "focus": row["focus"],
                    "fatal_flaw_check": row["fatal_flaw_check"],
                }
            )
        for row in pointwise_rows:
            side = str(row["judgment_side"])
            candidate_side = str(row["candidate_side"])
            artifacts.setdefault(side, {}).setdefault("pointwise_evaluation", {}).setdefault(candidate_side, []).append(
                {
                    "criterion": row["criterion"],
                    "score": row["score"],
                    "evidence": row["evidence"],
                    "strengths": row["strengths"],
                    "weaknesses": row["weaknesses"],
                }
            )
        for row in alignment_rows:
            side = str(row["judgment_side"])
            artifacts.setdefault(side, {}).setdefault("feature_alignment", []).append(
                {
                    "criterion": row["criterion"],
                    "a_core_advantage": row["a_core_advantage"],
                    "b_core_advantage": row["b_core_advantage"],
                    "closer_to_requirement": row["closer_to_requirement"],
                    "why": row["why"],
                }
            )
        for row in penalty_rows:
            side = str(row["judgment_side"])
            candidate_side = str(row["candidate_side"])
            artifacts.setdefault(side, {}).setdefault("penalty_assessment", {}).setdefault(candidate_side, []).append(
                {
                    "penalty_type": row["penalty_type"],
                    "found": bool(row["found"]),
                    "details": row["details"],
                    "severity": row["severity"],
                }
            )
        for row in assessment_rows:
            side = str(row["judgment_side"])
            artifacts.setdefault(side, {}).setdefault("criterion_assessments", []).append(
                {
                    "criterion": row["criterion"],
                    "analysis_a": row["analysis_a"],
                    "analysis_b": row["analysis_b"],
                    "edge": row["edge"],
                }
            )
        return artifacts

    def get_manual_review_items(
        self,
        status: str = "pending",
        limit: Optional[int] = None,
    ) -> List[Dict]:
        query = "SELECT * FROM manual_review_queue WHERE 1=1"
        params: List = []

        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY created_at ASC, review_id ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self.db_manager.execute_query(query, tuple(params))
        items = []
        for row in rows:
            payload = dict(row)
            try:
                payload["active_dimensions"] = json.loads(payload.pop("active_dimensions_json"))
            except Exception:
                payload["active_dimensions"] = []
            items.append(payload)
        return items

    def _normalize_manual_winner(self, manual_winner: str, model_a: str, model_b: str) -> str:
        normalized = (manual_winner or "").strip()
        if not normalized:
            raise ValueError("manual_winner cannot be empty")

        upper_value = normalized.upper()
        if upper_value in {"A", "MODEL_A", "POS1"}:
            return "A"
        if upper_value in {"B", "MODEL_B", "POS2"}:
            return "B"
        if upper_value in {"TIE", "DRAW"}:
            return "TIE"

        if normalized == model_a:
            return "A"
        if normalized == model_b:
            return "B"

        lower_value = normalized.lower()
        if lower_value == model_a.lower():
            return "A"
        if lower_value == model_b.lower():
            return "B"

        raise ValueError(
            f"manual_winner must be one of A/B/TIE/{model_a}/{model_b}, got: {manual_winner}"
        )

    def apply_manual_review(
        self,
        match_id: str,
        manual_winner: str,
        reviewer_id: str = "",
        manual_confidence: Optional[float] = None,
        manual_reason: str = "",
        imported_from: str = "",
    ) -> List[str]:
        rows = self.db_manager.execute_query(
            """
            SELECT
                mrq.active_dimensions_json,
                m.match_id,
                m.model_a,
                m.model_b
            FROM matches m
            LEFT JOIN manual_review_queue mrq ON mrq.match_id = m.match_id
            WHERE m.match_id = ?
            """,
            (match_id,),
        )
        if not rows:
            raise ValueError(f"match_id not found: {match_id}")

        required_columns = {"model_pos1", "model_pos2", "raw_winner"}
        if not required_columns.issubset(self._get_table_columns("dimension_match_records")):
            raise RuntimeError(
                "manual review import requires the position-aware v2 schema "
                "(dimension_match_records must include model_pos1/model_pos2/raw_winner)"
            )

        row = dict(rows[0])
        normalized_winner = self._normalize_manual_winner(
            manual_winner,
            row["model_a"],
            row["model_b"],
        )
        confidence = 1.0 if manual_confidence is None else float(manual_confidence)
        confidence = max(0.0, min(1.0, confidence))

        if normalized_winner == "A":
            outcome = "a_win"
            final_preference_prob = 1.0
        elif normalized_winner == "B":
            outcome = "b_win"
            final_preference_prob = 0.0
        else:
            outcome = "tie"
            final_preference_prob = 0.5

        active_dimensions = json.loads(row.get("active_dimensions_json") or "[]")

        with self.db_manager.transaction() as conn:
            conn.execute(
                """
                UPDATE manual_review_queue
                SET
                    status = 'resolved',
                    manual_winner = ?,
                    manual_confidence = ?,
                    manual_reason = ?,
                    reviewer_id = ?,
                    imported_from = ?,
                    reviewed_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE match_id = ?
                """,
                (
                    normalized_winner,
                    confidence,
                    manual_reason,
                    reviewer_id,
                    imported_from,
                    match_id,
                ),
            )

            conn.execute(
                """
                UPDATE matches
                SET
                    outcome = ?,
                    final_winner = ?,
                    final_preference_prob = ?,
                    final_confidence = ?,
                    entropy = 0.0,
                    confidence_weight = ?,
                    is_consistent = 1,
                    used_for_mle = ?,
                    decision_reason = ?
                WHERE match_id = ?
                """,
                (
                    outcome,
                    normalized_winner,
                    final_preference_prob,
                    confidence,
                    confidence,
                    1 if normalized_winner in {"A", "B"} else 0,
                    "manual_review_resolved",
                    match_id,
                ),
            )

            conn.execute(
                """
                UPDATE bidirectional_judgments
                SET
                    is_consistent = 1,
                    final_winner = ?,
                    final_preference_prob = ?,
                    final_confidence = ?,
                    entropy = 0.0,
                    confidence_weight = ?
                WHERE match_id = ?
                """,
                (
                    normalized_winner,
                    final_preference_prob,
                    confidence,
                    confidence,
                    match_id,
                ),
            )

            dimension_rows = conn.execute(
                """
                SELECT record_id, model_pos1, model_pos2
                FROM dimension_match_records
                WHERE match_id = ?
                """,
                (match_id,),
            ).fetchall()

            for dimension_row in dimension_rows:
                record_id = dimension_row["record_id"]
                model_pos1 = dimension_row["model_pos1"]

                if normalized_winner == "TIE":
                    raw_winner = "TIE"
                    winner = None
                    loser = None
                    result = "tie"
                    preference_prob = 0.5
                    used_for_mle = 0
                else:
                    winner = row["model_a"] if normalized_winner == "A" else row["model_b"]
                    loser = row["model_b"] if normalized_winner == "A" else row["model_a"]
                    raw_winner = "A" if model_pos1 == winner else "B"
                    result = "a_win" if normalized_winner == "A" else "b_win"
                    preference_prob = 1.0 if raw_winner == "A" else 0.0
                    used_for_mle = 1

                conn.execute(
                    """
                    UPDATE dimension_match_records
                    SET
                        raw_winner = ?,
                        result = ?,
                        winner = ?,
                        loser = ?,
                        weight = ?,
                        preference_prob = ?,
                        confidence = ?,
                        entropy = 0.0,
                        is_consistent = 1,
                        used_for_mle = ?
                    WHERE record_id = ?
                    """,
                    (
                        raw_winner,
                        result,
                        winner,
                        loser,
                        confidence,
                        preference_prob,
                        confidence,
                        used_for_mle,
                        record_id,
                    ),
                )

        return active_dimensions

    def query(
        self,
        sampled_dimension: Optional[str] = None,
        model_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict]:
        query = "SELECT * FROM matches WHERE 1=1"
        params: List = []

        if sampled_dimension:
            query += " AND sampled_dimension = ?"
            params.append(sampled_dimension)

        if model_name:
            query += " AND (model_a = ? OR model_b = ?)"
            params.extend([model_name, model_name])

        query += " ORDER BY created_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self.db_manager.execute_query(query, tuple(params))
        return [dict(row) for row in rows]

    def get_by_id(self, match_id: str) -> Optional[Dict]:
        rows = self.db_manager.execute_query(
            "SELECT * FROM matches WHERE match_id = ?",
            (match_id,),
        )
        return dict(rows[0]) if rows else None

    def get_match_count(
        self,
        sampled_dimension: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> int:
        query = "SELECT COUNT(*) AS count FROM matches WHERE 1=1"
        params: List = []
        if sampled_dimension:
            query += " AND sampled_dimension = ?"
            params.append(sampled_dimension)
        if model_name:
            query += " AND (model_a = ? OR model_b = ?)"
            params.extend([model_name, model_name])
        rows = self.db_manager.execute_query(query, tuple(params))
        return int(rows[0]["count"]) if rows else 0

    def get_dimension_records(
        self,
        dimension: Optional[str] = None,
        model_name: Optional[str] = None,
        only_mle: bool = False,
        query_ids: Optional[List[int]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict]:
        query = "SELECT * FROM dimension_match_records WHERE 1=1"
        params: List = []

        if dimension:
            query += " AND dimension = ?"
            params.append(dimension)
        if model_name:
            query += " AND (model_a = ? OR model_b = ?)"
            params.extend([model_name, model_name])
        if only_mle:
            query += " AND used_for_mle = 1"
        if query_ids:
            placeholders = ",".join(["?"] * len(query_ids))
            query += f" AND query_id IN ({placeholders})"
            params.extend(query_ids)

        query += " ORDER BY created_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self.db_manager.execute_query(query, tuple(params))
        return [dict(row) for row in rows]

    def get_query_ids_grouped_by_json_field(self, field_name: str) -> Dict[str, List[int]]:
        rows = self.db_manager.execute_query(
            f"SELECT query_id, {field_name} FROM query_metadata ORDER BY query_id ASC"
        )
        grouped: Dict[str, List[int]] = {}
        for row in rows:
            query_id = int(row["query_id"])
            try:
                values = json.loads(row[field_name] or "[]")
            except Exception:
                values = []
            if not isinstance(values, list):
                continue
            for value in values:
                text = str(value).strip()
                if text:
                    grouped.setdefault(text, []).append(query_id)
        return grouped

    def get_query_ids_grouped_by_text_field(self, field_name: str) -> Dict[str, List[int]]:
        rows = self.db_manager.execute_query(
            f"SELECT query_id, {field_name} FROM query_metadata ORDER BY query_id ASC"
        )
        grouped: Dict[str, List[int]] = {}
        for row in rows:
            value = str(row[field_name] or "").strip()
            if not value:
                continue
            grouped.setdefault(value, []).append(int(row["query_id"]))
        return grouped

    def get_query_ids_grouped_by_domain(self) -> Dict[str, List[int]]:
        return self.get_query_ids_grouped_by_json_field("domain_tags_json")

    def get_query_ids_grouped_by_domain1(self) -> Dict[str, List[int]]:
        return self.get_query_ids_grouped_by_text_field("domain1")

    def get_query_ids_grouped_by_domain2(self) -> Dict[str, List[int]]:
        return self.get_query_ids_grouped_by_text_field("domain2")

    def get_query_ids_with_usable_mle_records(self) -> List[int]:
        rows = self.db_manager.execute_query(
            "SELECT DISTINCT query_id FROM dimension_match_records WHERE used_for_mle = 1 ORDER BY query_id ASC"
        )
        return [int(row["query_id"]) for row in rows]

    def get_record_count_for_query_ids(
        self,
        query_ids: List[int],
        dimension: Optional[str] = None,
        only_mle: bool = True,
    ) -> int:
        if not query_ids:
            return 0

        placeholders = ",".join(["?"] * len(query_ids))
        query = f"SELECT COUNT(*) AS count FROM dimension_match_records WHERE query_id IN ({placeholders})"
        params: List = list(query_ids)

        if dimension:
            query += " AND dimension = ?"
            params.append(dimension)
        if only_mle:
            query += " AND used_for_mle = 1"

        rows = self.db_manager.execute_query(query, tuple(params))
        return int(rows[0]["count"]) if rows else 0

    def get_dimension_match_count(
        self,
        dimension: str,
        model_name: Optional[str] = None,
        include_ties: bool = True,
    ) -> int:
        query = "SELECT COUNT(*) AS count FROM dimension_match_records WHERE dimension = ?"
        params: List = [dimension]
        if model_name:
            query += " AND (model_a = ? OR model_b = ?)"
            params.extend([model_name, model_name])
        if not include_ties:
            query += " AND result != 'tie'"
        rows = self.db_manager.execute_query(query, tuple(params))
        return int(rows[0]["count"]) if rows else 0

    def get_dimension_win_rate(self, dimension: str, model_name: str) -> float:
        rows = self.db_manager.execute_query(
            """
            SELECT
                SUM(CASE
                    WHEN result = 'a_win' AND model_a = ? THEN 1
                    WHEN result = 'b_win' AND model_b = ? THEN 1
                    ELSE 0
                END) AS wins,
                COUNT(*) AS matches
            FROM dimension_match_records
            WHERE dimension = ? AND (model_a = ? OR model_b = ?)
            """,
            (model_name, model_name, dimension, model_name, model_name),
        )
        if not rows or int(rows[0]["matches"]) == 0:
            return 0.0
        return float(rows[0]["wins"]) / float(rows[0]["matches"])
