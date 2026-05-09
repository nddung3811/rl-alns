import sys

print("Checking line by line imports from main.py...", flush=True)
with open("main.py", "r") as f:
    for line in f:
        if line.startswith("import") or line.startswith("from"):
            print(f"Executing: {line.strip()}", flush=True)
            try:
                exec(line)
            except Exception as e:
                print(f"Error executing {line.strip()}: {e}", flush=True)
print("Finished checking imports.", flush=True)
