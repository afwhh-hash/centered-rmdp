"""Budget tracking for Phase I."""
from .core import SaddleOracle


class EnvelopeBudgetExhausted(RuntimeError):
    """A requested training operation would exceed its envelope-call budget."""


class BudgetedOracle(SaddleOracle):
    """Count initialization and reset calls as well as saddle operator calls."""
    def __init__(self, mdp, center, envelope_budget, **kwargs):
        super().__init__(mdp, center, **kwargs)
        self.envelope_budget = envelope_budget

    def require(self, count=1):
        if self.envelope_calls + count > self.envelope_budget:
            raise EnvelopeBudgetExhausted(
                f'Operation needs {count} envelope calls but only '
                f'{self.envelope_budget-self.envelope_calls} remain')

    def envelope(self, y):
        self.require()
        return super().envelope(y)

    def __call__(self, z):
        # Do not increment the operator counter for an operation never started.
        self.require()
        return super().__call__(z)
