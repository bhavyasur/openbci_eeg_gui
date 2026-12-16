# Neuro Lab EEG/EMG Acquisition GUI

## Install on macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python neuro_lab_gui.py
```

## Demo mode (no board required)

Leave **Demo mode — simulated signals, no board required** checked, enter a test participant code, choose a task, and press **Start recording + timer**. The GUI displays four animated synthetic channels and saves a data CSV, events CSV, and metadata JSON.

All demo output is marked as simulated. It is for checking the interface, timing, and file workflow only; it is not physiological data and must not be used for research analysis.

To use the OpenBCI board, uncheck Demo mode, connect the board, refresh/select its serial port, and connect.
