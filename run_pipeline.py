"""Run the whole project: python run_pipeline.py [--from STEP]"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["download", "clean", "features", "weather", "train", "evaluate", "dashboard"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from", dest="start", choices=STEPS, default=STEPS[0], help="skip the steps before this"
    )
    environment = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1"}
    for step in STEPS[STEPS.index(parser.parse_args().start) :]:
        print(f"[{step}]", flush=True)
        began = time.time()
        # A separate process per step hands its memory back before the next one starts.
        command = [sys.executable, "-c", f"from flightdelay.{step} import main; main()"]
        subprocess.run(command, env=environment, check=True)
        print(f"[{step}] done in {time.time() - began:.0f}s", flush=True)
