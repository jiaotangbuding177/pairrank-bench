"""
Evaluation model registry backed by config/models.yaml.
"""
from typing import Dict, List, Optional


class ModelRegistry:
    def __init__(self, config: Dict):
        self.config = config
        self.providers = config.get("providers", {})
        self.model_registry = config.get("model_registry", {})
        self.generation_config = config.get("generation_config", {})

    def list_models(self, group: str = "evaluation_models", enabled_only: bool = True) -> List[Dict]:
        models = self.model_registry.get(group, [])
        if enabled_only:
            models = [item for item in models if item.get("enabled", True)]
        return models

    def get_model_names(self, group: str = "evaluation_models", enabled_only: bool = True) -> List[str]:
        return [item["name"] for item in self.list_models(group=group, enabled_only=enabled_only)]

    def get_model_config(self, model_name: str, group: str = "evaluation_models") -> Optional[Dict]:
        for item in self.list_models(group=group, enabled_only=False):
            if item["name"] != model_name:
                continue
            provider_name = item.get("provider")
            provider = self.providers.get(provider_name, {})
            return {
                **provider,
                **item,
            }
        return None

