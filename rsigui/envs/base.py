from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

@dataclass
class Task:
    domain: str
    template: str
    seed: int
    goal: str
    param_hash: str
    step_budget: int
    key: str = ''
    meta: dict = field(default_factory=dict)

@dataclass
class Screen:
    image: Image.Image
    context: str | None = None
    text: str | None = None
    elements: list = field(default_factory=list)
    activity: str | None = None

    def package(self) -> str | None:
        if self.activity:
            return self.activity.split('/')[0].split('{')[-1].strip()
        return self.context
