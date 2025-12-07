from enum import Enum


class Metric(Enum):
    LOSS = 0
    ACCURACY = 1
    PRECISION = 2
    RECALL = 3
    F1 = 4