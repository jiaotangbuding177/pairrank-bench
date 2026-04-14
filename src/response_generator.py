"""
Response generation and cache management for PairRank-Bench.

Cache behavior:
- Canonical layout: data/responses/by_query/query_0001/<model>.json
- Legacy mirror:    data/responses/<model>/<query_id>.jsonl

The generator always tries cache first. This allows a separate pre-generation
step to populate responses ahead of evaluation runs.
"""
import json
import logging
import hashlib
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from models import Response

logger = logging.getLogger(__name__)


class ResponseGenerator:
    def __init__(self, model_config: Dict[str, Any], generation_config: Dict[str, Any]):
        self.model_config = model_config
        self.generation_config = generation_config
        self.response_dir = Path(__file__).resolve().parents[1] / "data" / "responses"
        self.response_dir.mkdir(parents=True, exist_ok=True)
        self.query_index_dir = self.response_dir / "by_query"
        self.query_index_dir.mkdir(parents=True, exist_ok=True)

        self.client = OpenAI(
            api_key=model_config.get("api_key", ""),
            base_url=model_config.get("api_endpoint", ""),
        )

        logger.info("Initialized ResponseGenerator: %s", model_config.get("name", "unknown"))

    @staticmethod
    def validate_model_config(model_config: Dict[str, Any]):
        required_fields = ["name", "api_endpoint", "api_key", "model_id"]
        missing = [field for field in required_fields if not model_config.get(field)]
        if missing:
            raise ValueError(
                f"Model config for {model_config.get('name', 'unknown')} is missing fields: {missing}"
            )

    @staticmethod
    def _normalize_query_id(query_id: int) -> str:
        return f"query_{int(query_id):04d}"

    def get_query_response_dir(self, query_id: int) -> Path:
        return self.query_index_dir / self._normalize_query_id(query_id)

    def get_query_response_path(self, model_name: str, query_id: int) -> Path:
        return self.get_query_response_dir(query_id) / f"{model_name}.json"

    def get_legacy_response_path(self, model_name: str, query_id: int) -> Path:
        return self.response_dir / model_name / f"{query_id}.jsonl"

    def _get_generation_config_hash(self) -> str:
        config_str = json.dumps(self.generation_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()

    def _is_o1_preview_family(self) -> bool:
        model_id = str(self.model_config.get("model_id", "") or "").lower()
        model_name = str(self.model_config.get("name", "") or "").lower()
        return model_id.startswith("o1") or model_name.startswith("o1")

    def _build_completion_kwargs(self, query: str) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.model_config.get("model_id", ""),
            "messages": [{"role": "user", "content": query}],
        }

        temperature = self.generation_config.get("temperature")
        top_p = self.generation_config.get("top_p")
        max_tokens = self.generation_config.get("max_tokens")
        seed = self.generation_config.get("seed") if self.generation_config.get("seed_enabled", True) else None

        if temperature is not None:
            kwargs["temperature"] = temperature
        if seed is not None:
            kwargs["seed"] = seed

        if self._is_o1_preview_family():
            # o1-preview on the current proxy accepts max_completion_tokens but rejects top_p,
            # and passing generic max_tokens is rewritten into an invalid zero value upstream.
            if max_tokens:
                kwargs["max_completion_tokens"] = max_tokens
            return kwargs

        if top_p is not None:
            kwargs["top_p"] = top_p
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return kwargs

    def _response_to_dict(self, response: Response) -> Dict[str, Any]:
        return {
            "model_name": response.model_name,
            "query_id": response.query_id,
            "content": response.content,
            "generation_time": response.generation_time,
            "timestamp": response.timestamp.isoformat(),
            "generation_config": response.generation_config,
        }

    def _load_response_from_path(self, file_path: Path) -> Optional[Response]:
        if not file_path.exists():
            return None

        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)

            return Response(
                model_name=data["model_name"],
                query_id=data["query_id"],
                content=data["content"],
                generation_time=data["generation_time"],
                timestamp=datetime.fromisoformat(data["timestamp"]),
                generation_config=data.get("generation_config"),
            )
        except Exception as exc:
            logger.error("Failed to load cached response %s: %s", file_path, exc)
            return None

    def load_response(self, model_name: str, query_id: int) -> Optional[Response]:
        preferred_paths = [
            self.get_query_response_path(model_name, query_id),
            self.get_legacy_response_path(model_name, query_id),
        ]
        for file_path in preferred_paths:
            response = self._load_response_from_path(file_path)
            if response is not None:
                return response
        return None

    def generate(
        self,
        query: str,
        model_name: str,
        query_id: Optional[int] = None,
        max_retries: int = 3,
        use_cache: bool = True,
    ) -> Optional[Response]:
        if use_cache and query_id is not None:
            cached = self.load_response(model_name, query_id)
            if cached is not None:
                logger.info("Reusing cached response: model=%s, query_id=%s", model_name, query_id)
                return cached

        for attempt in range(max_retries):
            try:
                start_time = time.time()
                completion = self.client.chat.completions.create(
                    **self._build_completion_kwargs(query)
                )

                generation_time = time.time() - start_time
                response = Response(
                    model_name=model_name,
                    query_id=query_id or 0,
                    content=completion.choices[0].message.content,
                    generation_time=generation_time,
                    timestamp=datetime.now(),
                    generation_config={
                        **self.generation_config,
                        "config_hash": self._get_generation_config_hash(),
                    },
                )
                logger.info(
                    "Generated response: model=%s, query_id=%s, time=%.2fs",
                    model_name,
                    query_id,
                    generation_time,
                )
                return response
            except Exception as exc:
                wait_time = 2 ** attempt
                logger.warning(
                    "Response generation failed (attempt %s/%s): %s; retrying in %ss",
                    attempt + 1,
                    max_retries,
                    exc,
                    wait_time,
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    logger.error(
                        "Response generation exhausted retries: model=%s, query_id=%s",
                        model_name,
                        query_id,
                    )
                    return None

    def batch_generate(
        self,
        queries: List[str],
        model_name: str,
        query_ids: Optional[List[int]] = None,
    ) -> List[Response]:
        responses: List[Response] = []
        if query_ids is None:
            query_ids = list(range(len(queries)))

        for index, (query, query_id) in enumerate(zip(queries, query_ids), start=1):
            logger.info("Batch generation progress: %s/%s", index, len(queries))
            response = self.generate(query, model_name, query_id)
            if response:
                responses.append(response)

        logger.info("Batch generation finished: %s/%s succeeded", len(responses), len(queries))
        return responses

    def save_response(self, response: Response, model_name: str):
        response_data = self._response_to_dict(response)

        query_dir = self.get_query_response_dir(response.query_id)
        query_dir.mkdir(parents=True, exist_ok=True)
        query_path = self.get_query_response_path(model_name, response.query_id)
        with open(query_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(response_data, ensure_ascii=False, indent=2) + "\n")

        legacy_path = self.get_legacy_response_path(model_name, response.query_id)
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        with open(legacy_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(response_data, ensure_ascii=False) + "\n")

        logger.debug("Saved response cache: %s", query_path)

    def generate_with_retry(
        self,
        query: str,
        model_name: str,
        query_id: Optional[int] = None,
        max_retries: int = 3,
        use_cache: bool = True,
    ) -> Optional[Response]:
        return self.generate(query, model_name, query_id, max_retries, use_cache=use_cache)
