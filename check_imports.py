print("Importing config...")
import config
print("Importing numpy...")
import numpy as np
print("Importing matplotlib...")
import matplotlib
matplotlib.use('Agg')
print("Importing algorithms...")
from src.algorithms import ALNS, ALNS_ada
from src.algorithms.rl.q_assisted import ALNS_Q
print("All imports successful!")

