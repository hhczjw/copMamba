"""Select the vendored scan package before importing any model implementation."""

from pathlib import Path
import sys

# The Vim-compatible bidirectional implementation differs from stock mamba_ssm.
vendor = Path(__file__).resolve().parents[2] / "third_party" / "mamba"
sys.path.insert(0, str(vendor))
import mamba_ssm

if not Path(mamba_ssm.__file__).resolve().is_relative_to(vendor):
    raise ImportError("Load COP-Mamba before importing a system mamba_ssm package.")
