
#!/bin/bash

cd "$(dirname "$0")"

echo "================================"
echo "   NEURO LAB GUI"
echo "================================"

# Check Python
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 is required. Install it from https://www.python.org/downloads/"
    read -p "Press Enter to close..."
    exit 1
fi

# Create virtual environment if missing
if [ ! -d ".venv" ]; then
    echo "Creating Python environment..."
    python3 -m venv .venv
fi

# Activate environment
source .venv/bin/activate

# Install/update dependencies
echo "Installing required packages..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Launch GUI
echo "Starting Neuro Lab..."
python neuro_lab_gui.py

echo "Neuro Lab closed."
read -p "Press Enter to close..."
