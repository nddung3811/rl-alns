import sys

with open("main.py", "r", encoding="utf-8") as f:
    content = f.read()

# Replace non-ASCII characters with ASCII descriptions or just remove them
clean_content = content.encode("ascii", "ignore").decode("ascii")

if content != clean_content:
    print("Non-ASCII characters found and removed.")
    with open("main.py", "w", encoding="ascii") as f:
        f.write(clean_content)
else:
    print("No non-ASCII characters found.")
