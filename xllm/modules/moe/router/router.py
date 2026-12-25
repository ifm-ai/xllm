import abc
from abc import ABC
from typing import Optional

from torch import Tensor
from torch import nn


class Router(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abc.abstractmethod
    def forward(self, x: Tensor, load_balancing_type: Optional[str] = None):
        raise NotImplemented
