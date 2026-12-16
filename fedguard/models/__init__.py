"""Shared model architecture (FraudNet)."""

from .fraud_net import FraudNet, count_parameters, get_weights, set_weights

__all__ = ["FraudNet", "get_weights", "set_weights", "count_parameters"]
