import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multiprocessing as mp
from src.utils.data_loader import MarineDataset
from src.algorithms.q_learning import ALNS_Q, QLearningOperatorSelector

def worker_train(dataset_path: str, iterations: int, output_q_path: str):
    """
    Worker function to run ALNS_Q on a specific dataset and save its Q-table.
    """
    print(f"[Worker] Starting training on {dataset_path}")
    dataset = MarineDataset(dataset_path)
    
    # Initialize a clean selector for this worker
    selector = QLearningOperatorSelector()
    
    # Run training
    solver = ALNS_Q(dataset=dataset, selector=selector)
    result = solver.solve(iterations=iterations, learn=True)
    
    # Save the local Q-table
    selector.save(output_q_path)
    print(f"[Worker] Finished {dataset_path}. Best cost: {result['final_cost']:.2f}. Saved Q-table to {output_q_path}")

def main():
    datasets_to_run = [
        "marine_debris_50_clustered_outliers_01.csv",
        "marine_debris_50_clustered_outliers_02.csv",
        "marine_debris_100_clustered_outliers_01.csv"
    ]
    
    # Check if files exist
    for p in datasets_to_run:
        if not os.path.exists(p):
            print(f"Error: Dataset {p} not found. Please adjust path.")
            return

    iterations_per_worker = 1000  # Adjust as needed
    
    worker_outputs = [
        "results/q_worker_1.npz",
        "results/q_worker_2.npz",
        "results/q_worker_3.npz"
    ]
    
    # Ensure results dir exists
    os.makedirs("results", exist_ok=True)
    
    processes = []
    
    print("=== STARTING PARALLEL TRAINING ===")
    for ds, out in zip(datasets_to_run, worker_outputs):
        p = mp.Process(target=worker_train, args=(ds, iterations_per_worker, out))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("=== PARALLEL TRAINING FINISHED ===")
    
    print("=== MERGING Q-TABLES ===")
    # Initialize a master selector to hold the merged result
    master_selector = QLearningOperatorSelector()
    
    # Clear initial uniform values since we want pure merge from workers
    master_selector.Q.fill(0)
    master_selector.visits.fill(0)
    
    for out in worker_outputs:
        worker_selector = QLearningOperatorSelector()
        worker_selector.load(out)
        
        # Merge this worker into the master
        master_selector.merge_from_worker(worker_selector.Q, worker_selector.visits)
        print(f"Merged {out}. Total visits tracked: {master_selector.visits.sum()}")
        
    # Save final merged Q-table
    merged_path = "results/q_merged_outliers.npz"
    master_selector.save(merged_path)
    print(f"Successfully merged all Q-tables into {merged_path}")
    
    # Cleanup temporary worker files
    for out in worker_outputs:
        if os.path.exists(out):
            os.remove(out)

if __name__ == "__main__":
    main()
