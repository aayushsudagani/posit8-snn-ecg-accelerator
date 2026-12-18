"""Re-exports the project-wide AAMI metrics (ECG_NEURO/metrics.py) for phase 2."""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parent.parent.parent / 'metrics.py'
_spec = importlib.util.spec_from_file_location('ecg_project_metrics', _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

aami_metrics = _mod.aami_metrics
format_metrics = _mod.format_metrics
metrics_to_row = _mod.metrics_to_row
CLASS_NAMES = _mod.CLASS_NAMES
