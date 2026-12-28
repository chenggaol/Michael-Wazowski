"""STEP 7: python src/run.py train Mike-Walk ...   or   python src/run.py play Mike-Walk ..."""

import sys

import mike_walk  # noqa: F401  (registers the task)
from mjlab.scripts import play, train

if __name__ == "__main__":
  mode = sys.argv.pop(1) if len(sys.argv) > 1 else ""
  if mode not in ("train", "play"):
    sys.exit("Usage: python src/run.py [train|play] Mike-Walk [options]")
  {"train": train, "play": play}[mode].main()
