"""Make tests import this copy of hospital_sim, not the installed original."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
