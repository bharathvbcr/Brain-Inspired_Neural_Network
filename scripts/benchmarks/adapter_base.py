"""Common adapter interface and optional plugin loader (e.g., locally installed NEST/GeNN)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib
import os
from pathlib import Path
from typing import Any, Protocol

from scripts.benchmarks.fixture_io import Fixture


@dataclass
class AdapterResult:
    simulator: str
    track: str
    wall_secs: float
    synaptic_deliveries: int
    synaptic_deliveries_per_sec: float
    source_spikes: int
    peak_rss_bytes: int
    spike_count: int
    spike_raster_sha256: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimulatorAdapter(Protocol):
    name: str
    supported_tracks: tuple[str, ...]

    def run(
        self,
        fixture: Fixture,
        warmup: int = 1,
        dump_spikes_path: Path | None = None,
    ) -> AdapterResult: ...


def discover_optional_plugins() -> dict[str, str]:
    """Discover optional user-installed plugin adapters (e.g., NEST or GeNN).

    Users who compile NEST or GeNN locally can expose adapter modules via
    `BINN_BENCH_PLUGINS="nest=my_pkg.nest_adapter,genn=my_pkg.genn_adapter"`.
    """
    plugins: dict[str, str] = {}
    spec = os.environ.get("BINN_BENCH_PLUGINS", "").strip()
    if not spec:
        return plugins
    for entry in spec.split(","):
        if "=" not in entry:
            continue
        name, module_path = entry.split("=", 1)
        name = name.strip().lower()
        module_path = module_path.strip()
        if name and module_path:
            plugins[name] = module_path
    return plugins


def load_adapter(name: str) -> SimulatorAdapter:
    builtins = {
        "brian2": "scripts.benchmarks.adapter_brian2",
        "norse": "scripts.benchmarks.adapter_norse",
        "snntorch": "scripts.benchmarks.adapter_snntorch",
    }
    key = name.lower()
    if key in builtins:
        mod = importlib.import_module(builtins[key])
        return mod.get_adapter()
    plugins = discover_optional_plugins()
    if key in plugins:
        mod = importlib.import_module(plugins[key])
        return mod.get_adapter()
    raise ValueError(f"unknown simulator adapter '{name}'")
