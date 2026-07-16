"""Local compatibility shim for torch_timeseries on Windows.

The upstream package imports every dataset from its top-level __init__.py.
That eagerly imports Traffic.py, which imports the Unix-only ``resource``
module.  Keep this package side-effect free and delegate submodules to the
installed torch_timeseries package.
"""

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
    _candidate = Path(_root) / __name__
    if _candidate.is_dir() and _candidate.resolve() != _current_dir:
        _candidate_str = str(_candidate)
        if _candidate_str not in __path__:
            __path__.append(_candidate_str)
