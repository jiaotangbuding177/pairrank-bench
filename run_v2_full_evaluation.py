"""
High-level v2 evaluator orchestration.
"""
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from critic_evaluator import CriticEvaluator
from database_manager import DatabaseManager
from init_db import init_database
from leaderboard_generator import LeaderboardGenerator
from match_executor import MatchExecutor
from match_scheduler import MatchScheduler
from match_storage import MatchStorage
from mle_engine import MLEEngine
from model_registry import ModelRegistry
from query_manager import QueryManager
from response_generator import ResponseGenerator


class V2Evaluator:
    def __init__(
        self,
        db_path: str,
        query_file: str,
        critic_model_path: Optional[str] = None,
        models_config: Optional[Dict] = None,
        critic_config: Optional[Dict] = None,
        benchmark_source_path: Optional[str] = None,
        use_bidirectional: bool = True,
        entropy_threshold: float = 0.65,
    ):
        if not use_bidirectional:
            raise ValueError("v2 evaluator is critic-bidirectional only")

        self.root_dir = ROOT_DIR
        self.db_path = self._resolve_path(db_path)
        self.query_file = self._resolve_path(query_file)
        self.critic_config = critic_config or self._load_critic_config()
        self.critic_model_path = self._resolve_model_reference(
            critic_model_path or self._select_critic_model_reference()
        )
        self.benchmark_source_path = (
            self._resolve_path(benchmark_source_path)
            if benchmark_source_path
            else str(ROOT_DIR.parent / "WritingBench-main" / "benchmark_query" / "benchmark_all.jsonl")
        )

        init_database(self.db_path, force=False)
        self.db_manager = DatabaseManager(self.db_path)
        self.match_storage = MatchStorage(self.db_manager)
        self.query_manager = QueryManager(
            taxonomy_config_path=str(ROOT_DIR / "config" / "capability_taxonomy.yaml"),
            benchmark_source_path=self.benchmark_source_path,
        )
        self.mle_engine = MLEEngine(self.db_manager, self.match_storage)
        self.leaderboard_generator = LeaderboardGenerator(self.mle_engine)
        self.critic_evaluator = CriticEvaluator(
            critic_model_path=self.critic_model_path,
            use_transformers=self.critic_config.get("critic", {}).get("backend", "transformers") == "transformers",
            runtime_config=self.critic_config.get("critic", {}),
        )

        self.model_config = models_config or self._load_models_config()
        self.model_registry = ModelRegistry(self.model_config)
        self.response_generators: Dict[str, ResponseGenerator] = {}
        self.scheduler = MatchScheduler(self.mle_engine, self.query_manager)
        self.match_executor = MatchExecutor(
            response_generators=self.response_generators,
            critic_evaluator=self.critic_evaluator,
            match_storage=self.match_storage,
            entropy_threshold=entropy_threshold,
        )

        self.queries = self.query_manager.load_queries(
            self.query_file,
            benchmark_source_path=self.benchmark_source_path,
        )
        self.match_storage.sync_query_metadata(self.queries)

    def _resolve_path(self, path_value: str) -> str:
        candidate = Path(path_value)
        if candidate.is_absolute():
            return str(candidate)
        return str((ROOT_DIR / candidate).resolve())

    def _load_models_config(self) -> Dict:
        return load_yaml_config(str(ROOT_DIR / "config" / "models.yaml"))

    def _load_critic_config(self) -> Dict:
        return load_yaml_config(str(ROOT_DIR / "config" / "critic.yaml"))

    def _select_critic_model_reference(self) -> str:
        critic_section = self.critic_config.get("critic", {})
        return (
            critic_section.get("model_path")
            or critic_section.get("hf_repo_id")
            or critic_section.get("source_url")
            or ""
        )

    def _resolve_model_reference(self, model_reference: str) -> str:
        if not model_reference:
            raise ValueError("critic model reference cannot be empty")

        if model_reference.startswith("https://huggingface.co/"):
            parts = model_reference.replace("https://huggingface.co/", "").split("/")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
            return model_reference

        if model_reference.startswith("http://") or model_reference.startswith("https://"):
            return model_reference

        candidate = Path(model_reference)
        if candidate.is_absolute() or candidate.exists():
            return str(candidate if candidate.is_absolute() else candidate.resolve())

        resolved_local = ROOT_DIR / candidate
        if resolved_local.exists():
            return str(resolved_local.resolve())

        # Fall back to passing through a remote model id such as owner/repo.
        return model_reference

    def initialize_models(self, model_names: Optional[List[str]] = None) -> None:
        model_names = model_names or self.model_registry.get_model_names()
        self.mle_engine.register_models(model_names)
        generation_config = self.model_registry.generation_config

        for model_name in model_names:
            config = self.model_registry.get_model_config(model_name)
            if config is None:
                raise ValueError(f"Model {model_name} is missing from config/models.yaml")
            ResponseGenerator.validate_model_config(config)
            self.response_generators[model_name] = ResponseGenerator(config, generation_config)

    def list_available_models(self) -> List[str]:
        return self.model_registry.get_model_names()

    def _load_annotated_queries(self, query_file: Optional[str] = None):
        path = self._resolve_path(query_file) if query_file else self.query_file
        self.queries = self.query_manager.load_queries(
            path,
            benchmark_source_path=self.benchmark_source_path,
        )
        self.match_storage.sync_query_metadata(self.queries)
        return self.queries

    def _run_matches_for_pair(
        self,
        model_a: str,
        model_b: str,
        capability: str,
        queries: List,
        max_matches: int,
    ) -> int:
        from models import ScheduledMatch
        import uuid

        match_count = 0
        for query in queries[:max_matches]:
            scheduled_match = ScheduledMatch(
                match_id=str(uuid.uuid4()),
                model_a=model_a,
                model_b=model_b,
                query=query,
                sampled_dimension=capability,
                priority_score=1.0,
            )
            result = self.match_executor.execute_match(scheduled_match)
            if result is not None:
                match_count += 1

        self.mle_engine.solve_dimension(capability)
        return match_count
