"""SEParity: socio-economic parity constraints and metrics."""

from .metrics import calculate_metrics, calculate_ppr, calculate_continuous_ppr
from .evaluation import SEParityDifference

try:
    from .constraints import SEParity
except ModuleNotFoundError as exc:  # pragma: no cover - depends on optional runtime deps
    if exc.name != "fairlearn":
        raise
    SEParity = None  # type: ignore[assignment]

__all__ = ["SEParity", "SEParityDifference", "calculate_metrics", "calculate_ppr", "calculate_continuous_ppr"]
