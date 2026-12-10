from pathlib import Path

# Project root
ROOT = Path(__file__).parent

# Folders
folders = [
    "data",
    "models",
    "experiments",
    "notebooks",
    "reports",
    "src",
    "app"
]

# Files
files = [
    "README.md",
    "requirements.txt",
    ".gitignore",

    "src/__init__.py",
    "src/data.py",
    "src/models.py",
    "src/train.py",
    "src/evaluate.py",
    "src/utils.py",

    "app/app.py"
]

# Create folders
for folder in folders:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

# Create empty files
for file in files:
    path = ROOT / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)

print("Project structure created successfully!")