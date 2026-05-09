import os
import sys

os.environ["MAIN_RL_PHASE"] = "test"
os.environ["MAIN_RUN_MODE"] = "parallel_by_seed"
os.environ["MAIN_ALGORITHMS"] = "ALNS_RL_Direct"
os.environ["MAIN_DATASETS"] = "marine_debris_50_heterogeneous_01.csv"
os.environ["MAIN_RL_EVAL_ITERATIONS"] = "100"
os.environ["MAIN_NUM_RUNS"] = "3"

import main
main.main()
