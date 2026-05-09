import os
import subprocess
import time

env = os.environ.copy()
env["MAIN_RL_PHASE"] = "test"
env["MAIN_RUN_MODE"] = "parallel_by_seed"
env["MAIN_ALGORITHMS"] = "ALNS_RL_Direct"
env["MAIN_DATASETS"] = "marine_debris_50_heterogeneous_01.csv"
env["MAIN_RL_EVAL_ITERATIONS"] = "100" # Use a small number to test
env["MAIN_NUM_RUNS"] = "3"

print("Starting main.py...")
t0 = time.time()
process = subprocess.Popen(
    ["python", "main.py"],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1
)

for line in process.stdout:
    print(f"OUT: {line.strip()}")

process.wait()
t1 = time.time()
print(f"Finished in {t1-t0:.2f}s with return code {process.returncode}")
