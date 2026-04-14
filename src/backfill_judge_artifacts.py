"""
Backfill normalized judge artifacts from stored bidirectional judgment JSON.
"""
import logging
import os
import sys

from database_manager import DatabaseManager
from match_storage import MatchStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Backfill normalized judge artifact tables")
    parser.add_argument(
        "--db-path",
        default="../data/database/pairrank_v2.db",
        help="Database path relative to src/",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of matches to backfill",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(script_dir, args.db_path)
    db_manager = DatabaseManager(db_path)
    storage = MatchStorage(db_manager)
    restored = storage.backfill_judge_artifacts(limit=args.limit)
    logger.info("Backfilled normalized judge artifacts for %s matches", restored)
    sys.exit(0)


if __name__ == "__main__":
    main()
