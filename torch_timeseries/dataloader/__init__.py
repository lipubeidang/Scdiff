"""Side-effect free dataloader imports for torch_timeseries on Windows."""

from pathlib import Path
import site
import sys

_current_dir = Path(__file__).resolve().parent
__path__ = [str(_current_dir)]

_roots = []
try:
    _roots.extend(site.getsitepackages())
except AttributeError:
    pass

try:
    _roots.append(site.getusersitepackages())
except AttributeError:
    pass

_roots.extend(sys.path)

for _root in _roots:
    if not _root:
        continue
    _candidate = Path(_root) / "torch_timeseries" / "dataloader"
    if _candidate.is_dir() and _candidate.resolve() != _current_dir:
        _candidate_str = str(_candidate)
        if _candidate_str not in __path__:
            __path__.append(_candidate_str)

from .sliding_window import SlidingWindow
from .sliding_window_ts import SlidingWindowTS
from .ETT import ETTHLoader, ETTMLoader
from .noverlap_window_ts import NoneOverlapWindowTS

forecast_loaders = [
    "SlidingWindowTS",
    "SlidingWindow",
    "NoneOverlapWindowTS",
]

__all__ = forecast_loaders + ["ETTHLoader", "ETTMLoader"]
