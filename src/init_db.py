"""
Database initialization for PairRank-Bench v2.

The v2 schema is critic-first and MLE-first:
- no online Elo update tables in the primary pipeline
- every match stores bidirectional critic metadata
- every active capability receives a dimension-level record
"""
import logging
import os
import sys

from database_manager import DatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    model_name TEXT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS query_metadata (
    query_id INTEGER PRIMARY KEY,
    query_text TEXT NOT NULL,
    capability_mask_json TEXT NOT NULL,
    domain_tags_json TEXT NOT NULL,
    language_tags_json TEXT NOT NULL,
    annotations_json TEXT,
    needs_review BOOLEAN DEFAULT 0,
    review_reason TEXT DEFAULT '',
    domain1 TEXT,
    domain2 TEXT,
    lang TEXT,
    checklist_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    model_a TEXT NOT NULL,
    model_b TEXT NOT NULL,
    query_id INTEGER NOT NULL,
    sampled_dimension TEXT NOT NULL,
    outcome TEXT NOT NULL,
    final_winner TEXT NOT NULL,
    final_preference_prob REAL NOT NULL,
    final_confidence REAL NOT NULL,
    entropy REAL NOT NULL,
    confidence_weight REAL NOT NULL,
    is_consistent BOOLEAN NOT NULL,
    used_for_mle BOOLEAN NOT NULL,
    decision_reason TEXT NOT NULL,
    capability_mask_json TEXT NOT NULL,
    domain_tags_json TEXT NOT NULL,
    language_tags_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_a) REFERENCES models(model_name),
    FOREIGN KEY (model_b) REFERENCES models(model_name),
    FOREIGN KEY (query_id) REFERENCES query_metadata(query_id)
);

CREATE TABLE IF NOT EXISTS bidirectional_judgments (
    match_id TEXT PRIMARY KEY,
    judgment_ab_json TEXT NOT NULL,
    judgment_ba_json TEXT NOT NULL,
    is_consistent BOOLEAN NOT NULL,
    final_winner TEXT NOT NULL,
    final_preference_prob REAL NOT NULL,
    final_confidence REAL NOT NULL,
    entropy REAL NOT NULL,
    confidence_weight REAL NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (match_id) REFERENCES matches(match_id)
);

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
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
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
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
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
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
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
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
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
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
    UNIQUE(match_id, judgment_side, criterion_index)
);

CREATE TABLE IF NOT EXISTS dimension_match_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    dimension TEXT NOT NULL,
    model_a TEXT NOT NULL,
    model_b TEXT NOT NULL,
    model_pos1 TEXT NOT NULL,
    model_pos2 TEXT NOT NULL,
    raw_winner TEXT NOT NULL,
    result TEXT NOT NULL,
    winner TEXT,
    loser TEXT,
    weight REAL NOT NULL,
    preference_prob REAL NOT NULL,
    confidence REAL NOT NULL,
    entropy REAL NOT NULL,
    is_consistent BOOLEAN NOT NULL,
    used_for_mle BOOLEAN NOT NULL,
    query_id INTEGER NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (match_id) REFERENCES matches(match_id),
    UNIQUE(match_id, dimension, model_pos1, model_pos2)
);

CREATE TABLE IF NOT EXISTS manual_review_queue (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL UNIQUE,
    query_id INTEGER NOT NULL,
    sampled_dimension TEXT NOT NULL,
    active_dimensions_json TEXT NOT NULL,
    model_a TEXT NOT NULL,
    model_b TEXT NOT NULL,
    query_text TEXT NOT NULL,
    response_a_text TEXT NOT NULL,
    response_b_text TEXT NOT NULL,
    response_a_path TEXT,
    response_b_path TEXT,
    original_outcome TEXT NOT NULL,
    original_decision_reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    manual_winner TEXT,
    manual_confidence REAL,
    manual_reason TEXT,
    reviewer_id TEXT,
    imported_from TEXT,
    reviewed_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (match_id) REFERENCES matches(match_id)
);

CREATE TABLE IF NOT EXISTS mle_solve_history (
    solve_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dimension TEXT NOT NULL,
    model_scores_json TEXT NOT NULL,
    match_count INTEGER NOT NULL,
    convergence_status TEXT NOT NULL,
    log_likelihood REAL,
    solve_time REAL NOT NULL,
    metadata_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_query_metadata_dimension
    ON query_metadata(query_id);
CREATE INDEX IF NOT EXISTS idx_matches_dimension
    ON matches(sampled_dimension);
CREATE INDEX IF NOT EXISTS idx_matches_models
    ON matches(model_a, model_b);
CREATE INDEX IF NOT EXISTS idx_matches_query
    ON matches(query_id);
CREATE INDEX IF NOT EXISTS idx_dimension_records_dimension
    ON dimension_match_records(dimension);
CREATE INDEX IF NOT EXISTS idx_dimension_records_models
    ON dimension_match_records(model_a, model_b);
CREATE INDEX IF NOT EXISTS idx_dimension_records_mle
    ON dimension_match_records(dimension, used_for_mle);
CREATE INDEX IF NOT EXISTS idx_judge_rubrics_match
    ON judge_rubrics(match_id, judgment_side);
CREATE INDEX IF NOT EXISTS idx_judge_pointwise_match
    ON judge_pointwise_items(match_id, judgment_side, candidate_side);
CREATE INDEX IF NOT EXISTS idx_judge_alignment_match
    ON judge_feature_alignments(match_id, judgment_side);
CREATE INDEX IF NOT EXISTS idx_judge_penalties_match
    ON judge_penalties(match_id, judgment_side, candidate_side);
CREATE INDEX IF NOT EXISTS idx_judge_assessments_match
    ON judge_criterion_assessments(match_id, judgment_side);
CREATE INDEX IF NOT EXISTS idx_manual_review_status
    ON manual_review_queue(status, created_at);
CREATE INDEX IF NOT EXISTS idx_manual_review_models
    ON manual_review_queue(model_a, model_b);
CREATE INDEX IF NOT EXISTS idx_mle_history_dimension
    ON mle_solve_history(dimension, created_at);
"""


def init_database(db_path: str, force: bool = False) -> bool:
    if force and os.path.exists(db_path):
        logger.warning("Force mode enabled, deleting database: %s", db_path)
        os.remove(db_path)

    db_manager = DatabaseManager(db_path)
    logger.info("Initializing PairRank-Bench v2 database: %s", db_path)

    try:
        with db_manager.transaction() as conn:
            conn.executescript(SCHEMA_SQL)

        for table_name in [
            "models",
            "query_metadata",
            "matches",
            "bidirectional_judgments",
            "judge_rubrics",
            "judge_pointwise_items",
            "judge_feature_alignments",
            "judge_penalties",
            "judge_criterion_assessments",
            "dimension_match_records",
            "manual_review_queue",
            "mle_solve_history",
        ]:
            if not db_manager.table_exists(table_name):
                raise RuntimeError(f"table creation failed: {table_name}")
        return True
    except Exception as exc:
        logger.error("Database initialization failed: %s", exc)
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Initialize PairRank-Bench v2 database")
    parser.add_argument(
        "--db-path",
        default="../data/database/pairrank_v2.db",
        help="Database path relative to src/",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the existing database before creating the v2 schema",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(script_dir, args.db_path)

    if init_database(db_path, force=args.force):
        logger.info("Database ready: %s", db_path)
        sys.exit(0)

    logger.error("Database initialization failed")
    sys.exit(1)


if __name__ == "__main__":
    main()
