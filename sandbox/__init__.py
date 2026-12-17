"""Interactive sandbox. Runs the research engine in src/ unchanged and shows it in a browser."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
