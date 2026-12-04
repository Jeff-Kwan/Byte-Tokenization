"""Reusable execution policies, independent of model and training methodology."""
import os
from pathlib import Path

# Set before compiler/backend imports; explicit external cache settings win.
_cache = Path(__file__).resolve().parents[1] / 'cache'
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(_cache / 'torchinductor'))
os.environ.setdefault('TRITON_CACHE_DIR', str(_cache / 'triton'))
