"""Run the shared SmartAFM gain controller with the Challenge 4 defaults."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "challenges_1_to_3"))
from afm31_v61 import p4_main

if __name__ == "__main__":
    p4_main()
