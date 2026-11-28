"""Default to the release data. The workflow can supply an independent run."""
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MARGINS_DATA", REPOSITORY / "data")).resolve()
RESULTS = Path(os.environ.get("MARGINS_RESULTS", REPOSITORY / "results")).resolve()
