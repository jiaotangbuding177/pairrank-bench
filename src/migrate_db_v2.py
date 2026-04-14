"""
Schema migration helper for PairRank-Bench v2.

The migration keeps legacy tables if they already exist, but it ensures the
new critic-first / MLE-first tables are available.
"""
import logging
import os
import sys

from database_manager import DatabaseManager
from init_db import SCHEMA_SQL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def migrate_to_v2(db_path: str) -> bool:
    if not os.path.exists(db_path):
        logger.error("Database file does not exist: %s", db_path)
        return False

    db_manager = DatabaseManager(db_path)
    try:
        with db_manager.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
        logger.info("v2 schema ensured for %s", db_path)
        return True
    except Exception as exc:
        logger.error("Migration failed: %s", exc)
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Migrate an existing PairRank database to v2")
    parser.add_argument(
        "--db-path",
        default="../data/database/pairrank_v2.db",
        help="Database path relative to src/",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(script_dir, args.db_path)

    if migrate_to_v2(db_path):
        logger.info("Database v2 migration completed: %s", db_path)
        sys.exit(0)

    logger.error("Database v2 migration failed")
    sys.exit(1)


if __name__ == "__main__":
    main()

