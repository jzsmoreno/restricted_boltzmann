"""Restricted Boltzmann Machine toolkit.

Authors: J. A. Moreno-Guerra.
Corresponding author: jzs.gm27@gmail.com.
"""

from pathlib import Path

from restricted_boltzmann.main import RestrictedBoltzmann
from restricted_boltzmann.tools import RBMReportGenerator

with open(Path(__file__).parent / "VERSION", encoding="utf-8") as _f:
    __version__ = _f.read().strip()

__all__ = ["RestrictedBoltzmann", "RBMReportGenerator", "__version__"]
