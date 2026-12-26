from dataclasses import dataclass

@dataclass
class Model:
    name: str
    repo: str
    priority: int
    available: bool | None = None
    latest_commit: str | None = None

@dataclass
class Personality:
    name: str
    tone: float
    gender: list[str]
    adapter_path: str | None
    dataset_path: str | None
    base_models: list[str]