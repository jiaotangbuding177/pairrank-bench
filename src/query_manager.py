"""
Query manager for the v2 annotated query protocol.

The loader joins:
- annotated v2 records (`query_id`, `meta_capabilities`, ...)
- raw WritingBench benchmark records (`index`, `query`, ...)
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set

import yaml

from models import Query

logger = logging.getLogger(__name__)


class QueryManager:
    """Loads and indexes v2 query records."""

    def __init__(
        self,
        taxonomy_config_path: str,
        benchmark_source_path: Optional[str] = None,
    ):
        self.taxonomy_config_path = taxonomy_config_path
        self.benchmark_source_path = benchmark_source_path
        self.taxonomy = self._load_taxonomy()
        self.valid_capabilities = set(self.taxonomy["meta_capabilities"].keys())
        self.valid_domain_tags = set(self.taxonomy["domain_tags"].keys())
        self.valid_language_tags = set(self.taxonomy["language_tags"].keys())

        self.queries: List[Query] = []
        self.queries_by_id: Dict[int, Query] = {}
        self.queries_by_capability: Dict[str, List[Query]] = {}
        self.queries_by_domain: Dict[str, List[Query]] = {}
        self.queries_by_language: Dict[str, List[Query]] = {}

    def _load_taxonomy(self) -> Dict:
        with open(self.taxonomy_config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def _resolve_benchmark_source_path(self, explicit_path: Optional[str] = None) -> Path:
        candidates = []
        if explicit_path:
            candidates.append(Path(explicit_path))
        if self.benchmark_source_path:
            candidates.append(Path(self.benchmark_source_path))

        repo_guess = (
            Path(__file__).resolve().parents[1].parent
            / "WritingBench-main"
            / "benchmark_query"
            / "benchmark_all.jsonl"
        )
        candidates.append(repo_guess)

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(
            "Unable to locate the raw WritingBench benchmark file needed "
            "to enrich annotated queries with query text."
        )

    def _load_raw_benchmark_map(self, benchmark_source_path: Optional[str] = None) -> Dict[int, Dict]:
        benchmark_path = self._resolve_benchmark_source_path(benchmark_source_path)
        records: Dict[int, Dict] = {}

        with open(benchmark_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                data = json.loads(line)
                query_id = data.get("index")
                if query_id is None:
                    logger.warning("Raw benchmark line %s missing index; skipped", line_number)
                    continue
                records[int(query_id)] = data

        logger.info("Loaded %s raw benchmark queries from %s", len(records), benchmark_path)
        return records

    def validate_capability_mask(self, mask: List[str]) -> List[str]:
        if not isinstance(mask, list):
            return []

        deduplicated: List[str] = []
        for capability in mask:
            if capability in self.valid_capabilities and capability not in deduplicated:
                deduplicated.append(capability)

        unknown = sorted(set(mask) - set(deduplicated))
        if unknown:
            logger.warning("Ignored unknown capability labels: %s", unknown)

        return deduplicated

    def _normalize_legacy_record(self, data: Dict) -> Query:
        capability_mask = self.validate_capability_mask(data.get("capability_mask", []))
        if not capability_mask:
            raise ValueError(f"legacy query {data.get('index')} has no valid capability labels")

        domain_tags = self._map_legacy_domain(data.get("domain1"))
        language_tags = self._map_legacy_language(data.get("lang"), data.get("query", ""))

        return Query(
            query_id=int(data["index"]),
            text=data["query"],
            capability_mask=capability_mask,
            domain_tags=domain_tags,
            language_tags=language_tags,
            annotations=[],
            needs_review=False,
            review_reason="",
            domain1=data.get("domain1"),
            domain2=data.get("domain2"),
            lang=data.get("lang"),
            checklist=data.get("checklist", []),
        )

    def _normalize_annotated_record(self, data: Dict, raw_benchmark_map: Dict[int, Dict]) -> Query:
        query_id = int(data["query_id"])
        raw_record = raw_benchmark_map.get(query_id, {})
        text = data.get("query") or raw_record.get("query")

        if not text:
            raise ValueError(f"annotated query {query_id} is missing raw query text")

        capability_mask = self.validate_capability_mask(data.get("meta_capabilities", []))
        if not capability_mask:
            raise ValueError(f"annotated query {query_id} has no valid meta_capabilities")

        domain_tags = data.get("domain_tags") or self._map_legacy_domain(raw_record.get("domain1"))
        language_tags = data.get("language_tags") or self._map_legacy_language(
            raw_record.get("lang"),
            text,
        )

        return Query(
            query_id=query_id,
            text=text,
            capability_mask=capability_mask,
            domain_tags=[tag for tag in domain_tags if tag in self.valid_domain_tags],
            language_tags=[tag for tag in language_tags if tag in self.valid_language_tags],
            annotations=data.get("annotations", []),
            needs_review=bool(data.get("needs_review", False)),
            review_reason=data.get("review_reason", ""),
            domain1=raw_record.get("domain1"),
            domain2=raw_record.get("domain2"),
            lang=raw_record.get("lang"),
            checklist=raw_record.get("checklist", []),
        )

    def _map_legacy_domain(self, domain1: Optional[str]) -> List[str]:
        mapping = {
            "Academic & Engineering": "academic_engineering",
            "Finance & Business": "finance_business",
            "Politics & Law": "politics_law",
            "Literature & Arts": "literature_arts",
            "Education": "education",
            "Advertising & Marketing": "advertising_marketing",
        }
        if not domain1:
            return []
        mapped = mapping.get(domain1)
        return [mapped] if mapped else []

    def _map_legacy_language(self, lang: Optional[str], text: str) -> List[str]:
        tags: List[str] = []
        if lang == "zh":
            tags.append("chinese")
        elif lang == "en":
            tags.append("english")

        if any("\u4e00" <= char <= "\u9fff" for char in text) and "chinese" not in tags:
            tags.append("chinese")
        if any(char.isascii() and char.isalpha() for char in text) and "english" not in tags:
            tags.append("english")
        if "chinese" in tags and "english" in tags:
            tags.append("bilingual")
        if len(text) >= self.taxonomy["language_tags"]["long_context"]["threshold"]:
            tags.append("long_context")

        return tags

    def load_queries(
        self,
        jsonl_path: str,
        benchmark_source_path: Optional[str] = None,
    ) -> List[Query]:
        records: List[Query] = []
        skipped_count = 0
        raw_benchmark_map: Dict[int, Dict] = {}

        with open(jsonl_path, "r", encoding="utf-8") as handle:
            first_line = handle.readline()
            if not first_line:
                raise ValueError(f"query file is empty: {jsonl_path}")

        first_record = json.loads(first_line)
        if "query_id" in first_record and "meta_capabilities" in first_record:
            raw_benchmark_map = self._load_raw_benchmark_map(benchmark_source_path)

        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if "query_id" in data and "meta_capabilities" in data:
                        query = self._normalize_annotated_record(data, raw_benchmark_map)
                    else:
                        query = self._normalize_legacy_record(data)
                    records.append(query)
                except Exception as exc:
                    skipped_count += 1
                    logger.warning("Skipped query line %s: %s", line_number, exc)

        self.queries = records
        self._build_indices()
        logger.info("Loaded %s queries and skipped %s invalid lines", len(records), skipped_count)
        return records

    def _build_indices(self):
        self.queries_by_id = {query.query_id: query for query in self.queries}
        self.queries_by_capability = {}
        self.queries_by_domain = {}
        self.queries_by_language = {}

        for query in self.queries:
            for capability in query.capability_mask:
                self.queries_by_capability.setdefault(capability, []).append(query)
            for domain_tag in query.domain_tags:
                self.queries_by_domain.setdefault(domain_tag, []).append(query)
            for language_tag in query.language_tags:
                self.queries_by_language.setdefault(language_tag, []).append(query)

    def get_query_by_id(self, query_id: int) -> Optional[Query]:
        return self.queries_by_id.get(query_id)

    def get_queries(
        self,
        capability: Optional[str] = None,
        domain_tag: Optional[str] = None,
        language_tag: Optional[str] = None,
    ) -> List[Query]:
        candidate_ids: Optional[Set[int]] = None

        if capability:
            candidate_ids = {
                query.query_id
                for query in self.queries_by_capability.get(capability, [])
            }
        if domain_tag:
            domain_ids = {
                query.query_id
                for query in self.queries_by_domain.get(domain_tag, [])
            }
            candidate_ids = domain_ids if candidate_ids is None else candidate_ids & domain_ids
        if language_tag:
            language_ids = {
                query.query_id
                for query in self.queries_by_language.get(language_tag, [])
            }
            candidate_ids = language_ids if candidate_ids is None else candidate_ids & language_ids

        if candidate_ids is None:
            return list(self.queries)

        return [self.queries_by_id[query_id] for query_id in sorted(candidate_ids)]

    def get_queries_by_capability(self, capability: str) -> List[Query]:
        return self.get_queries(capability=capability)

    def get_capability_distribution(self) -> Dict[str, int]:
        return {
            capability: len(queries)
            for capability, queries in self.queries_by_capability.items()
        }

    def get_active_capabilities(self) -> List[str]:
        return sorted(self.queries_by_capability.keys())

