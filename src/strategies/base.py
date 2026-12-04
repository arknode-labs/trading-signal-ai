"""Abstract base class for trading strategies."""

from abc import ABC, abstractmethod


class StrategyBase(ABC):
    """Abstract base for all trading strategies."""

    name: str = ""
    description: str = ""
    asset: str = "ALL"
    direction: str = "BOTH"
    def __init__(self, params: dict | None = None):
        self.params = params or {}

    @abstractmethod
    def generate_signals(self):
        """Generate trading signals."""

    @abstractmethod
    def get_parameter_grid(self) -> dict[str, list]:
        """Return parameter combinations to sweep."""

    def get_entry_rules(self) -> dict:
        """Return entry rules as JSONB-compatible dict."""
        return {"description": "Not specified", "params": self.params}

    def get_exit_rules(self) -> dict:
        """Return exit rules as JSONB-compatible dict."""
        return {"description": "Not specified", "params": self.params}
