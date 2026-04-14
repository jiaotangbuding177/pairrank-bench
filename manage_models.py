"""
Simple model registry management utility for PairRank-Bench v2.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import load_yaml_config
from model_registry import ModelRegistry


def main():
    registry = ModelRegistry(load_yaml_config(str(ROOT_DIR / "config" / "models.yaml")))

    print("Enabled evaluation models:")
    for model in registry.list_models():
        print(
            f"- {model['name']} | provider={model['provider']} | "
            f"model_id={model['model_id']} | enabled={model.get('enabled', True)}"
        )


if __name__ == "__main__":
    main()

