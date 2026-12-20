"""从原始文本到全部表格和插图。用单线程减少并行计算带来的浮点差异。"""
import os
from pathlib import Path
import subprocess
import sys

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

steps = ["01_prepare_data.py", "03_baseline_check.py", "robustness.py",
         "04_experiments.py", "05_transfer.py", "archive.py", "plots.py", "verify.py"]
for filename in steps:
    print(f"\n>>> {filename}", flush=True)
    subprocess.run([sys.executable, "-u", str(Path(__file__).parent / filename)], check=True)
