"""
Shared config loading helpers for PairRank-Bench v2.
"""
import os
from typing import Any

import yaml


def _expand_env(value: str) -> str:
    if not (value.startswith("${") and value.endswith("}")):
        return value
    env_name = value[2:-1].strip()
    return os.getenv(env_name, "")


def _resolve_node(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: _resolve_node(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_resolve_node(value) for value in node]
    if isinstance(node, str):
        return _expand_env(node)
    return node


def load_yaml_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return _resolve_node(data)

