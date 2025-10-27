from dataclasses import dataclass

from web_app.utils.mixin import ToDictMixin


@dataclass
class ClassificationResult(ToDictMixin):
    label: int


@dataclass
class ClassificationProba(ToDictMixin):
    label: int
    confidence: float

@dataclass
class ClassificationProbaResult(ToDictMixin):
    prediction: list[ClassificationProba]