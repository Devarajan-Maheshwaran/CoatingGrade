"""Uniform Sample dataclass returned by every dataset loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Sample:
    image: Any
    mask: Any = None
    labels: dict[str, Any] = field(default_factory=dict)
    group_id: str = ""
    dataset_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    sample_id: str = ""
    label_standard: str = ""

    def __post_init__(self) -> None:
        if not self.dataset_id:
            raise ValueError("Sample.dataset_id is required")
        if not self.sample_id:
            meta_sid = str(self.meta.get("sample_id", "") or "")
            if meta_sid:
                self.sample_id = meta_sid
            elif isinstance(self.image, (str, Path)):
                self.sample_id = Path(self.image).name
            else:
                self.sample_id = f"{self.dataset_id}/{self.group_id or 'unresolved'}"
