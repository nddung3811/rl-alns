import os
import sys
import subprocess

def run_script(script_name, args):
    cmd = [sys.executable, f"src/experiments/{script_name}"] + args
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    print("=========================================")
    print("   DAgger-Style Offline RL Pipeline")
    print("=========================================")
    
    os.makedirs("data/buffers", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    
    # ROUND 1
    print("\n--- [ROUND 1] ---")
    run_script("collect_data.py", ["--round", "1", "--q_ratio", "0.20", "--adaptive_ratio", "0.40", "--random_ratio", "0.20"])
    run_script("offline_train.py", ["--round", "1"])
    
    # ROUND 2
    print("\n--- [ROUND 2] ---")
    run_script("collect_data.py", ["--round", "2", "--q_ratio", "0.50", "--adaptive_ratio", "0.30", "--random_ratio", "0.20"])
    run_script("offline_train.py", ["--round", "2"])
    
    # ROUND 3
    print("\n--- [ROUND 3] ---")
    run_script("collect_data.py", ["--round", "3", "--q_ratio", "0.70", "--adaptive_ratio", "0.20", "--random_ratio", "0.10"])
    run_script("offline_train.py", ["--round", "3"])
    
    print("\n=========================================")
    print(" Pipeline Complete!")
    print(" To validate or test, run:")
    print(" python src/experiments/validate.py --model data/models/dagger_round_3_q.npz")
    print(" python src/experiments/test.py --model data/models/dagger_round_3_q.npz")
    print("=========================================")

if __name__ == "__main__":
    main()
