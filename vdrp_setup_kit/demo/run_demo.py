"""Run from the project folder:  python demo/run_demo.py"""
import sys
from pathlib import Path

from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vdrp.sandbox.docker_runner import run_in_docker

data_csv = ROOT / "demo" / "iris.csv"
load_iris(as_frame=True).frame.to_csv(data_csv, index=False)  # real Iris data
print(run_in_docker(ROOT / "demo" / "model_code.py", data_csv, "target"))
