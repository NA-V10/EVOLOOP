"""Load YAML configuration files and resolve the content-hash references in experiment configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from evoloop.contracts.base import Contract
from evoloop.contracts.benchmark import BenchmarkManifest
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.model import ModelConfig


def load_yaml_contract[C: Contract](path: Path, cls: type[C]) -> C:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return cls.model_validate(data)


@dataclass(frozen=True)
class ConfigCatalog:
    harness: dict[str, HarnessBundle] = field(default_factory=dict)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    benchmarks: dict[str, BenchmarkManifest] = field(default_factory=dict)

    @classmethod
    def load(cls, config_root: Path, manifest_paths: list[Path]) -> ConfigCatalog:
        harness = [load_yaml_contract(p, HarnessBundle) for p in sorted((config_root / "harness").glob("*.yaml"))]
        models = [load_yaml_contract(p, ModelConfig) for p in sorted((config_root / "models").glob("*.yaml"))]
        manifests = [load_yaml_contract(p, BenchmarkManifest) for p in manifest_paths]
        return cls(
            harness={h.content_hash(): h for h in harness},
            models={m.content_hash(): m for m in models},
            benchmarks={b.content_hash(): b for b in manifests},
        )

    def unresolved(self, config: ExperimentConfig) -> list[str]:
        problems: list[str] = []
        if config.initial_agent_version not in self.harness:
            problems.append(f"initial_agent_version {config.initial_agent_version} not found")
        for workload, model_hash in config.models.items():
            model = self.models.get(model_hash)
            if model is None:
                problems.append(f"model for {workload.value} ({model_hash}) not found")
            elif model.workload is not workload:
                problems.append(f"model {model_hash} is for {model.workload.value}, bound to {workload.value}")
        manifest = self.benchmarks.get(config.benchmark.manifest_hash)
        if manifest is None:
            problems.append(f"benchmark manifest {config.benchmark.manifest_hash} not found")
        elif (manifest.name, manifest.version) != (config.benchmark.name, config.benchmark.version):
            problems.append("benchmark name/version do not match the manifest")
        return problems
