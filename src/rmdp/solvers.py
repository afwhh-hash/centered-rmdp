"""Configuration and state shared by the experiment-specific recursions."""
from dataclasses import dataclass
import numpy as np
from .core import Point


@dataclass
class WarmStartConfig:
    max_iterations: int = 4000
    center_tolerance: float = 0.1
    acceptance: float = 0.7
    theta: float = 1.0
    eta: float = 0.04
    beta: float = 0.08
    xi: float = 0.15
    rho: float = 0.5
    log_every: int = 200

    def validate(self):
        if not isinstance(self.max_iterations,(int,np.integer)) or not isinstance(self.log_every,(int,np.integer)) or self.max_iterations < 0 or self.log_every < 1:
            raise ValueError('Invalid warm-start iteration budget/log interval')
        if not 0 < self.acceptance < 1 or not 0 < self.theta <= 1:
            raise ValueError('Require 0 < acceptance < 1 and 0 < theta <= 1')
        if not np.all(np.isfinite([self.center_tolerance,self.eta,self.beta,self.xi,self.rho])) or min(self.center_tolerance,self.eta,self.beta,self.xi,self.rho) <= 0:
            raise ValueError('Warm-start scales, margins, and tolerance must be positive')


@dataclass
class WarmStartResult:
    center: np.ndarray
    certificate: float
    domain: object
    point: Point
    c: np.ndarray
    iterations: int
    recenterings: list
    history: list
    counters: dict
    target_reached: bool
    elapsed_seconds: float
    config: WarmStartConfig
