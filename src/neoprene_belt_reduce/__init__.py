"""Chloroprene timing belt calendering peel-strength micro-batch reduction engine."""

from .cli import main as cli_main
from .http_api import CalenderHttpRouter, create_http_server
from .pipeline import CalenderPipeline, load_pipeline_config
from .roll_assembly import (
    CoalesceBudget,
    CoalesceEvent,
    CoalescingGate,
    MultiLineRollCoordinator,
    RollAssemblyService,
    RollKey,
    RollStrengthReceipt,
    simulate_coalescing_strategies,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CalenderHttpRouter",
    "CalenderPipeline",
    "cli_main",
    "create_http_server",
    "load_pipeline_config",
    "RollAssemblyService",
    "RollStrengthReceipt",
    "RollKey",
    "CoalescingGate",
    "MultiLineRollCoordinator",
    "CoalesceBudget",
    "CoalesceEvent",
    "simulate_coalescing_strategies",
]
