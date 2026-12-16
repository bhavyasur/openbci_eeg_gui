"""
Neuro Lab EEG/EMG Acquisition GUI
Prototype for OpenBCI + BrainFlow.

Protocol defaults:
- One task per recording
- 140-second session
- Participant cue every 5 seconds (28 cues; first cue at session start)
- Raw board data saved locally in OpenBCI GUI .txt format
- Separate cue/event log and JSON metadata

Install:
    python -m pip install -r requirements.txt
Run:
    python neuro_lab_gui.py

IMPORTANT:
Validate board model, channel montage, sampling rate, electrode setup, and
recording quality with your lab's approved protocol before collecting research data.
This software is an acquisition aid, not a medical device.
"""

from __future__ import annotations

import csv
import json
import math
import random
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal, QObject, QRectF, QEvent
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QListView, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QPushButton, QProgressBar,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget, QFileDialog, QCheckBox
)

try:
    import numpy as np
except ImportError:
    np = None

try:
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    from brainflow.board_shim import BrainFlowError
    from brainflow.data_filter import DataFilter, FilterTypes, NoiseTypes
    from serial.tools import list_ports
except ImportError:
    BoardShim = None
    BrainFlowInputParams = None
    BoardIds = None
    BrainFlowError = Exception
    DataFilter = None
    FilterTypes = None
    NoiseTypes = None
    list_ports = None


TASKS = {
    "Shoulder Shrugs": "SHOULDER SHRUGS",
    "Head Jerks": "HEAD JERKS",
    "Eye Blinks": "EYE BLINKS",
}

# This study configuration is specifically for the 8-channel OpenBCI Cyton.
# Daisy (16-channel) and Ganglion (4-channel) are intentionally not offered:
# their channel maps and acquisition settings do not match this fixed montage.
BOARD_OPTIONS = {
    "OpenBCI Cyton (8-channel)": ("CYTON_BOARD", 0),
}

MONTAGE_CHANNELS = {
    "1": ["F3", "F4", "Fz", "FCz", "Cz", "CPz", "EMG Trap", "EMG Delt"],
    "2": ["C3", "C4", "Cz", "P3", "P4", "Pz", "EMG Trap", "EMG Delt"],
    "3": ["CH 1", "CH 2", "CH 3", "CH 4", "CH 5", "CH 6", "EMG 7", "EMG 8"],
}

DEFAULT_CUSTOM_TYPES = ["EEG", "EEG", "EEG", "EEG", "EEG", "EEG", "EMG", "EMG"]

# ADS1299 gain code 6 is the Cyton's normal 24x default. Preserve that gain
# while changing only the requested SRB2 / power-down routing.
CYTON_GAIN_CODE = 6
CYTON_BIAS_INCLUDE = 1


def build_cyton_channel_command(
    channel: int,
    srb2_enabled: bool,
    enabled: bool = True,
) -> str:
    """Build an OpenBCI Cyton ADS1299 channel-setting command.

    Enabled EEG (referential) channels use SRB2. Enabled EMG (bipolar) channels
    keep SRB2 open and SRB1 disconnected so IN- remains the channel's
    differential input. Disabled channels (used in Montage 3 testing) are
    powered down (power_down=1) and disconnected from bias and SRB2.
    """
    if channel not in range(1, 9):
        raise ValueError("Cyton channel must be between 1 and 8")
    power_down = 0 if enabled else 1
    bias = CYTON_BIAS_INCLUDE if enabled else 0
    srb2 = 1 if (enabled and srb2_enabled) else 0
    # x + channel + power-down + gain + normal input + bias + SRB2 + SRB1 + X
    return f"x{channel}{power_down}{CYTON_GAIN_CODE}0{bias}{srb2}0X"


SCALE_OPTIONS_UV = ["Auto", "±50 µV", "±100 µV", "±200 µV", "±500 µV"]

APP_TITLE = "OPENBCI EEG / EMG ACQUISITION"


class NoWheelFilter(QObject):
    """Prevents mouse-wheel scrolling on Windows from changing unfocused QComboBox/QSpinBox values."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QSpinBox)):
            if not obj.hasFocus():
                event.ignore()
                return True
        return super().eventFilter(obj, event)


def safe_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "subject"


def format_openbci_txt_header(num_channels: int, sample_rate: int, board_label: str) -> list[str]:
    if "Daisy" in board_label:
        board_tag = "OpenBCI_GUI$BoardCytonSerialDaisy"
    elif "Ganglion" in board_label:
        board_tag = "OpenBCI_GUI$BoardGanglionWifi"
    elif "SIMULATED" in board_label:
        board_tag = "OpenBCI_GUI$BoardSynthetic"
    else:
        board_tag = "OpenBCI_GUI$BoardCytonSerial"

    exg_cols = [f"EXG Channel {i}" for i in range(num_channels)]
    accel_cols = ["Accel Channel 0", "Accel Channel 1", "Accel Channel 2"]
    tail_cols = [
        "Other Channel 0", "Other Channel 1", "Other Channel 2",
        "Other Channel 3", "Other Channel 4", "Other Channel 5", "Other Channel 6",
        "Analog Channel 0", "Analog Channel 1", "Analog Channel 2",
        "Timestamp", "Marker Channel", "Timestamp (Formatted)",
    ]
    column_line = ", ".join(["Sample Index", *exg_cols, *accel_cols, *tail_cols])
    return [
        "%OpenBCI Raw EXG Data",
        f"%Number of channels = {num_channels}",
        f"%Sample Rate = {sample_rate} Hz",
        f"%Board = {board_tag}",
        column_line,
    ]


def format_openbci_row(
    sample_idx: float,
    exg_vals: list[float],
    accel_vals: list[float],
    other_vals: list[float],
    analog_vals: list[float],
    ts_val: float,
    marker_val: float = 0.0,
) -> str:
    padded_other = (other_vals + [0.0] * 7)[:7]
    padded_analog = (analog_vals + [0.0] * 3)[:3]
    padded_accel = (accel_vals + [0.0] * 3)[:3]

    dt = datetime.fromtimestamp(ts_val)
    ts_formatted = dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{int((ts_val % 1) * 1000):03d}"
    ts_sci = f"{ts_val:.15E}"

    numeric_parts = [sample_idx, *exg_vals, *padded_accel, *padded_other, *padded_analog]
    parts = [str(v) for v in numeric_parts] + [ts_sci, str(marker_val), ts_formatted]
    return ", ".join(parts)


@dataclass
class Command:
    name: str
    payload: dict


class BoardWorker(QObject):
    """Owns BrainFlow objects on a dedicated Python thread."""
    status = Signal(str, str)          # message, severity
    connected = Signal(bool, int)     # connected, num_eeg_channels
    recording_started = Signal(str)
    recording_stopped = Signal(str)
    samples_received = Signal(list)   # list of per-channel sample lists
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self.commands: queue.Queue[Command] = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.running = True
        self.board = None
        self.board_id = None
        self.board_label = ""
        self.sampling_rate = 250
        self.eeg_channels: list[int] = []
        self.accel_channels: list[int] = []
        self.other_channels: list[int] = []
        self.analog_channels: list[int] = []
        self.pkg_ch: int = -1
        self.ts_ch: int = -1
        self.marker_ch: int = -1
        self.recording = False
        self.txt_file = None
        self.data_path: Optional[Path] = None
        self.last_flush = time.monotonic()

    def start(self):
        self.thread.start()

    def send(self, name: str, **payload):
        self.commands.put(Command(name, payload))

    def _run(self):
        while self.running:
            try:
                cmd = self.commands.get(timeout=0.04)
                if cmd.name == "connect":
                    self._connect(**cmd.payload)
                elif cmd.name == "configure_channels":
                    self._configure_cyton_references(**cmd.payload)
                elif cmd.name == "start_recording":
                    self._start_recording(**cmd.payload)
                elif cmd.name == "stop_recording":
                    self._stop_recording()
                elif cmd.name == "disconnect":
                    self._disconnect()
                elif cmd.name == "shutdown":
                    self._stop_recording()
                    self._disconnect()
                    self.running = False
            except queue.Empty:
                pass
            except Exception as exc:
                self.error.emit(str(exc))
            self._drain_board_data()

    def _populate_channel_indices(self):
        try:
            self.eeg_channels = list(BoardShim.get_eeg_channels(self.board_id))
        except Exception:
            self.eeg_channels = []
        try:
            self.accel_channels = list(BoardShim.get_accel_channels(self.board_id))
        except Exception:
            self.accel_channels = []
        try:
            self.other_channels = list(BoardShim.get_other_channels(self.board_id))
        except Exception:
            self.other_channels = []
        try:
            self.analog_channels = list(BoardShim.get_analog_channels(self.board_id))
        except Exception:
            self.analog_channels = []
        try:
            self.pkg_ch = int(BoardShim.get_package_num_channel(self.board_id))
        except Exception:
            self.pkg_ch = -1
        try:
            self.ts_ch = int(BoardShim.get_timestamp_channel(self.board_id))
        except Exception:
            self.ts_ch = -1
        try:
            self.marker_ch = int(BoardShim.get_marker_channel(self.board_id))
        except Exception:
            self.marker_ch = -1
        try:
            self.sampling_rate = int(BoardShim.get_sampling_rate(self.board_id))
        except Exception:
            self.sampling_rate = 250

    def _connect(
        self,
        board_label: str,
        port: str,
        channel_enabled: Optional[list[bool]] = None,
        channel_srb2: Optional[list[bool]] = None,
    ):
        if BoardShim is None:
            raise RuntimeError("BrainFlow is not installed. Run: pip install -r requirements.txt")
        if self.board is not None:
            raise RuntimeError("A board is already connected.")
        _, self.board_id = BOARD_OPTIONS[board_label]
        if self.board_id != 0:
            raise RuntimeError("This 8-channel montage/reference setup is configured only for the OpenBCI Cyton.")
        self.board_label = board_label
        params = BrainFlowInputParams()
        params.serial_port = port.strip()
        BoardShim.enable_dev_board_logger()
        self.board = BoardShim(self.board_id, params)
        try:
            self.board.prepare_session()
            self._populate_channel_indices()
            if len(self.eeg_channels) != 8:
                raise RuntimeError(
                    f"Expected 8 Cyton EEG/EMG inputs, but BrainFlow reported {len(self.eeg_channels)}."
                )
            self._configure_cyton_references(
                channel_enabled=channel_enabled,
                channel_srb2=channel_srb2,
                emit_status=False,
            )
            self.board.start_stream(45000)
        except Exception:
            try:
                if self.board.is_prepared():
                    self.board.release_session()
            finally:
                self.board = None
                self.board_id = None
                self.eeg_channels = []
            raise
        self.connected.emit(True, len(self.eeg_channels))
        self.status.emit(f"Connected to {board_label} on {port}", "success")

    def _configure_cyton_references(
        self,
        channel_enabled: Optional[list[bool]] = None,
        channel_srb2: Optional[list[bool]] = None,
        emit_status: bool = True,
    ):
        if self.board is None or self.board_id != 0:
            raise RuntimeError("The EEG/EMG reference setup requires an 8-channel OpenBCI Cyton.")

        enabled_flags = channel_enabled if (channel_enabled and len(channel_enabled) == 8) else [True] * 8
        srb2_flags = (
            channel_srb2
            if (channel_srb2 and len(channel_srb2) == 8)
            else [(ch <= 6) for ch in range(1, 9)]
        )
        for channel in range(1, 9):
            command = build_cyton_channel_command(
                channel=channel,
                srb2_enabled=srb2_flags[channel - 1],
                enabled=enabled_flags[channel - 1],
            )
            response = self.board.config_board(command)
            if isinstance(response, str) and "Failure" in response:
                raise RuntimeError(
                    f"OpenBCI rejected the configuration for channel {channel}: {response}"
                )
            # Firmware v0/v1 requires >10 ms between channel-setting commands.
            time.sleep(0.025)
        if emit_status:
            self.status.emit("Updated Cyton ADS1299 channel & reference setup", "success")

    def _start_recording(self, data_path: str):
        if self.board is None:
            raise RuntimeError("Connect to the OpenBCI board before recording.")
        if self.recording:
            raise RuntimeError("A recording is already in progress.")
        self.data_path = Path(data_path)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self.txt_file = self.data_path.open("w", newline="\n", encoding="utf-8")

        header_lines = format_openbci_txt_header(
            num_channels=len(self.eeg_channels) or 8,
            sample_rate=self.sampling_rate,
            board_label=self.board_label,
        )
        for line in header_lines:
            self.txt_file.write(line + "\n")

        self.recording = True
        self.last_flush = time.monotonic()
        # Discard any buffered pre-session samples so the file begins at session start.
        self.board.get_board_data()
        self.recording_started.emit(str(self.data_path))
        self.status.emit("Recording raw board data (.txt)", "success")

    def _write_samples_to_txt(self, data):
        if not self.txt_file:
            return
        n_rows, n_samples = data.shape
        lines = []
        for s_idx in range(n_samples):
            sample_idx = float(data[self.pkg_ch, s_idx]) if 0 <= self.pkg_ch < n_rows else float(s_idx)
            exg_vals = [float(data[ch, s_idx]) if ch < n_rows else 0.0 for ch in self.eeg_channels]
            accel_vals = [float(data[ch, s_idx]) if ch < n_rows else 0.0 for ch in self.accel_channels]
            other_vals = [float(data[ch, s_idx]) if ch < n_rows else 0.0 for ch in self.other_channels]
            analog_vals = [float(data[ch, s_idx]) if ch < n_rows else 0.0 for ch in self.analog_channels]
            ts_val = float(data[self.ts_ch, s_idx]) if 0 <= self.ts_ch < n_rows else time.time()
            marker_val = float(data[self.marker_ch, s_idx]) if 0 <= self.marker_ch < n_rows else 0.0

            lines.append(
                format_openbci_row(
                    sample_idx=sample_idx,
                    exg_vals=exg_vals,
                    accel_vals=accel_vals,
                    other_vals=other_vals,
                    analog_vals=analog_vals,
                    ts_val=ts_val,
                    marker_val=marker_val,
                )
            )
        if lines:
            self.txt_file.write("\n".join(lines) + "\n")

    def _filter_display_rows(self, raw_eeg):
        """OpenBCI GUI-style display filtering (bandpass + 60 Hz notch) on a copy only."""
        if np is None or DataFilter is None or FilterTypes is None or NoiseTypes is None:
            return raw_eeg[:, ::4].tolist()

        arr = np.array(raw_eeg, dtype=np.float64, copy=True)
        if arr.ndim != 2 or arr.shape[1] < 16 or self.sampling_rate <= 0:
            return arr[:, ::4].tolist()

        for row_idx in range(arr.shape[0]):
            ch_vec = np.ascontiguousarray(arr[row_idx])
            try:
                DataFilter.perform_bandpass(
                    ch_vec,
                    self.sampling_rate,
                    0.5,
                    45.0,
                    2,
                    FilterTypes.BUTTERWORTH.value,
                    0.0,
                )
            except Exception:
                ch_vec = ch_vec - np.mean(ch_vec)
            try:
                DataFilter.remove_environmental_noise(
                    ch_vec,
                    self.sampling_rate,
                    NoiseTypes.SIXTY.value,
                )
            except Exception:
                pass
            arr[row_idx] = ch_vec

        return arr[:, ::4].tolist()

    def _drain_board_data(self):
        if self.board is None:
            return
        try:
            data = self.board.get_board_data()
            if data is not None and data.size:
                if self.recording and self.txt_file:
                    self._write_samples_to_txt(data)
                    if time.monotonic() - self.last_flush >= 1.0:
                        self.txt_file.flush()
                        self.last_flush = time.monotonic()

                if self.eeg_channels:
                    valid_chs = [ch for ch in self.eeg_channels if ch < data.shape[0]]
                    if valid_chs:
                        chunk = self._filter_display_rows(data[valid_chs])
                        self.samples_received.emit(chunk)
        except Exception as exc:
            self.error.emit(f"Board data read failed: {exc}")

    def _stop_recording(self):
        if self.recording:
            self._drain_board_data()
            self.recording = False
            path = str(self.data_path) if self.data_path else ""
            try:
                if self.txt_file:
                    self.txt_file.flush()
                    self.txt_file.close()
            finally:
                self.txt_file = None
                self.data_path = None
            self.recording_stopped.emit(path)
            self.status.emit("Recording saved", "success")

    def _disconnect(self):
        if self.board is not None:
            self._stop_recording()
            try:
                self.board.stop_stream()
            finally:
                self.board.release_session()
                self.board = None
                self.board_id = None
                self.eeg_channels = []
            self.connected.emit(False, 8)
            self.status.emit("Board disconnected", "warning")

    def shutdown(self):
        self.send("shutdown")
        self.thread.join(timeout=5)


class CountdownRing(QFrame):
    """Circular countdown dial with a ticking-down progress arc."""

    def __init__(self):
        super().__init__()
        self.setObjectName("countdownRing")
        size = 240
        self.setFixedSize(size, size)
        self.fraction_remaining = 1.0
        self.active = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignCenter)

        self.number = QLabel("5")
        self.number.setAlignment(Qt.AlignCenter)
        self.number.setObjectName("countNumber")

        self.caption = QLabel("SECONDS")
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setObjectName("ringCaption")

        layout.addWidget(self.number)
        layout.addWidget(self.caption)

    def set_state(self, seconds_left: int, fraction_remaining: float, active: bool):
        self.number.setText(str(max(0, seconds_left)))
        self.fraction_remaining = max(0.0, min(1.0, fraction_remaining))
        self.active = active
        self.update()

    def set_seconds(self, value: int, fraction_remaining: float = 1.0):
        self.set_state(value, fraction_remaining, self.active)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        try:
            stroke = 10.0
            side = min(self.width(), self.height()) - stroke - 6.0
            x = (self.width() - side) / 2.0
            y = (self.height() - side) / 2.0
            circle_rect = QRectF(x, y, side, side)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#102229"))
            painter.drawEllipse(circle_rect)

            track_pen = QPen(QColor("#23414c"), stroke)
            track_pen.setCapStyle(Qt.RoundCap)
            painter.setPen(track_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(circle_rect)

            if self.fraction_remaining > 0.0:
                arc_color = QColor("#38d6e3") if self.active else QColor("#2496a6")
                arc_pen = QPen(arc_color, stroke)
                arc_pen.setCapStyle(Qt.RoundCap)
                painter.setPen(arc_pen)
                start_angle = 90 * 16
                span_angle = int(round(self.fraction_remaining * 360 * 16))
                painter.drawArc(circle_rect, start_angle, span_angle)
        finally:
            painter.end()


class DemoWaveform(QFrame):
    """Multi-channel trace viewer using the selected montage's active channels."""

    PALETTE = [
        "#55d4df", "#78dca7", "#e8bd70", "#b69be8",
        "#f08a7e", "#76b9f0", "#d99ae0", "#9ad67a",
    ]

    def __init__(self):
        super().__init__()
        self.setObjectName("waveform")
        self.num_channels = 8
        self.labels = [f"CH {i + 1}" for i in range(self.num_channels)]
        self.colors = [self.PALETTE[i % len(self.PALETTE)] for i in range(self.num_channels)]
        self.samples = [[] for _ in range(self.num_channels)]
        self.hardware_mode = False
        self.scale_mode = "Auto"
        self._update_height()

    def _update_height(self):
        per_ch = 50 if self.num_channels <= 8 else 38
        self.setMinimumHeight(max(260, 40 + self.num_channels * per_ch))

    def set_scale_mode(self, mode: str):
        self.scale_mode = mode
        self.update()

    def _fixed_uv_half_span(self) -> Optional[float]:
        mapping = {
            "±50 µV": 50.0,
            "±100 µV": 100.0,
            "±200 µV": 200.0,
            "±500 µV": 500.0,
        }
        return mapping.get(self.scale_mode)

    def set_channels(
        self,
        labels: list[str],
        hardware_mode: bool = False,
        colors: Optional[list[str]] = None,
    ):
        self.labels = labels if labels else ["CH 1"]
        self.num_channels = len(self.labels)
        if colors and len(colors) == self.num_channels:
            self.colors = list(colors)
        else:
            self.colors = [self.PALETTE[i % len(self.PALETTE)] for i in range(self.num_channels)]
        self.samples = [[] for _ in range(self.num_channels)]
        self.hardware_mode = hardware_mode
        self._update_height()
        self.update()

    def set_labels(self, labels: list[str], colors: Optional[list[str]] = None):
        if len(labels) != self.num_channels:
            self.set_channels(labels, self.hardware_mode, colors=colors)
            return
        self.labels = labels
        if colors and len(colors) == self.num_channels:
            self.colors = list(colors)
        self.update()

    def push(self, values: list[float], hardware_mode: bool = False):
        self.hardware_mode = hardware_mode
        if len(values) != self.num_channels:
            self.set_channels([f"CH {i + 1}" for i in range(len(values))], hardware_mode)
        for i, value in enumerate(values):
            self.samples[i].append(value)
            self.samples[i] = self.samples[i][-500:]
        self.update()

    def push_chunk(self, chunk: list[list[float]]):
        if not chunk or not chunk[0]:
            return
        n_chs = len(chunk)
        if n_chs != self.num_channels:
            self.set_channels([f"CH {i + 1}" for i in range(n_chs)], hardware_mode=True)
        else:
            self.hardware_mode = True
        n_samples = len(chunk[0])
        for s_idx in range(n_samples):
            for ch in range(n_chs):
                self.samples[ch].append(chunk[ch][s_idx])
                self.samples[ch] = self.samples[ch][-500:]
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        try:
            rect = QRectF(self.rect()).adjusted(14, 12, -14, -12)
            painter.setPen(QPen(QColor("#9cb0b8"), 1))
            painter.drawText(
                QRectF(rect.left(), rect.top() - 2, rect.width(), 18),
                Qt.AlignLeft | Qt.AlignVCenter,
                "LIVE SIGNAL PREVIEW",
            )

            if not any(self.samples):
                painter.setPen(QPen(QColor("#8aa0a9"), 1))
                painter.drawText(
                    rect,
                    Qt.AlignCenter,
                    "Connect board or start Demo Mode to preview signals",
                )
                return

            top_offset = 24.0
            lane_h = max(20.0, (rect.height() - top_offset) / max(1, self.num_channels))

            max_label_len = max((len(lbl) for lbl in self.labels), default=4)
            label_col_w = min(130.0, max(58.0, max_label_len * 8.0 + 14.0))
            trace_left = rect.left() + label_col_w
            trace_w = max(40.0, rect.right() - trace_left)
            fixed_uv = self._fixed_uv_half_span()

            for channel in range(self.num_channels):
                color = QColor(self.colors[channel % len(self.colors)])
                lane_top = rect.top() + top_offset + channel * lane_h
                lane_bottom = lane_top + lane_h
                ymid = lane_top + lane_h / 2.0

                painter.setPen(QPen(QColor("#233942"), 1))
                painter.drawLine(int(trace_left), int(ymid), int(rect.right()), int(ymid))

                lbl = self.labels[channel] if channel < len(self.labels) else f"CH {channel + 1}"
                painter.setPen(QPen(color, 1))
                painter.drawText(
                    QRectF(rect.left(), lane_top, label_col_w - 8.0, lane_h),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    lbl,
                )

                values = self.samples[channel]
                if len(values) > 1:
                    if fixed_uv is not None:
                        half_span = fixed_uv
                    elif self.hardware_mode:
                        window_abs = sorted(abs(v) for v in values[-200:])
                        p95_idx = min(len(window_abs) - 1, int(0.95 * (len(window_abs) - 1)))
                        half_span = max(window_abs[p95_idx], 100.0)
                    else:
                        half_span = 1.0

                    scale = (lane_h * 0.40) / max(half_span, 1e-6)
                    pad = 2.0
                    min_y = lane_top + pad
                    max_y = lane_bottom - pad

                    pen = QPen(color, 1.5)
                    pen.setCapStyle(Qt.RoundCap)
                    pen.setJoinStyle(Qt.RoundJoin)
                    painter.setPen(pen)

                    n = len(values)
                    step_x = trace_w / max(1, n - 1)
                    for idx in range(n - 1):
                        x1 = trace_left + idx * step_x
                        y1 = max(min_y, min(max_y, ymid - values[idx] * scale))
                        x2 = trace_left + (idx + 1) * step_x
                        y2 = max(min_y, min(max_y, ymid - values[idx + 1] * scale))
                        painter.drawLine(int(x1), int(y1), int(x2), int(y2))
        finally:
            painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1160, 860)
        self.worker = BoardWorker()
        self.worker.status.connect(self.set_status)
        self.worker.connected.connect(self.on_connected)
        self.worker.recording_started.connect(self.on_recording_started)
        self.worker.recording_stopped.connect(self.on_recording_stopped)
        self.worker.samples_received.connect(self.on_board_samples)
        self.worker.error.connect(self.show_error)
        self.worker.start()

        self.connected = False
        self.demo_active = False
        self.demo_elapsed = 0.0
        self.demo_sample_index = 0
        self.demo_file = None
        self.session_active = False
        self.session_start = 0.0
        self.last_cue_index = -1
        self.cue_count = 0
        self.duration = 140
        self.interval = 5
        self.task_name = "Shoulder Shrugs"
        self.current_data_path = None
        self.current_events_path = None
        self.meta_path = None
        self.events_file = None
        self.events_writer = None
        self.session_meta = {}

        # Montage 3 (custom/test) state
        self.channel_enabled: list[bool] = [True] * 8
        self.channel_types: list[str] = list(DEFAULT_CUSTOM_TYPES)
        self.custom_labels: list[str] = list(MONTAGE_CHANNELS["3"])
        self.channel_label_widgets: list[QLabel] = []
        self.channel_checkboxes: list[QCheckBox] = []
        self.channel_type_combos: list[QComboBox] = []
        self.channel_name_edits: list[QLineEdit] = []
        self.channel_cards: list[QFrame] = []

        self.output_root = Path.home() / "Documents" / "NeuroLabRecordings"

        self.tick = QTimer(self)
        self.tick.setInterval(40)
        self.tick.timeout.connect(self.update_session)
        self.demo_timer = QTimer(self)
        self.demo_timer.setInterval(40)
        self.demo_timer.timeout.connect(self.update_demo_data)

        self._build_ui()
        self._apply_strong_focus_to_inputs()
        self.demo_checkbox.toggled.connect(self.on_demo_toggled)
        self.rebuild_channel_inputs(8, hardware_mode=False)
        self.refresh_ports()
        self.start_button.setEnabled(True)

    @staticmethod
    def _configure_combo_popup(combo: QComboBox):
        combo.setFocusPolicy(Qt.StrongFocus)
        popup = QListView(combo)
        popup.setObjectName("comboPopup")
        popup.setUniformItemSizes(True)
        combo.setView(popup)

    def _apply_strong_focus_to_inputs(self):
        for widget in (*self.findChildren(QComboBox), *self.findChildren(QSpinBox)):
            widget.setFocusPolicy(Qt.StrongFocus)

    def _build_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setCentralWidget(scroll)

        central = QWidget()
        central.setMinimumWidth(760)
        scroll.setWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(16)

        header = QHBoxLayout()
        brand = QLabel("VITALE LAB")
        brand.setObjectName("brand")
        header.addWidget(brand)
        header.addStretch()
        self.connection_badge = QLabel("●  DISCONNECTED")
        self.connection_badge.setObjectName("disconnected")
        header.addWidget(self.connection_badge)
        root.addLayout(header)

        title = QLabel("EEG / EMG Acquisition")
        title.setObjectName("pageTitle")
        root.addWidget(title)

        conn = QFrame()
        conn.setObjectName("panel")
        cg = QGridLayout(conn)
        cg.setContentsMargins(18, 14, 18, 14)
        cg.setVerticalSpacing(10)
        cg.addWidget(self.section_label("BOARD CONNECTION"), 0, 0, 1, 4)

        self.board_combo = QComboBox()
        self.board_combo.addItems(BOARD_OPTIONS.keys())
        self._configure_combo_popup(self.board_combo)

        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self._configure_combo_popup(self.port_combo)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.connect_button = QPushButton("Connect board")
        self.connect_button.setObjectName("primary")
        self.connect_button.clicked.connect(self.connect_board)

        cg.addWidget(QLabel("Board"), 1, 0)
        cg.addWidget(self.board_combo, 1, 1)
        cg.addWidget(QLabel("Serial / dongle port"), 1, 2)
        port_wrap = QHBoxLayout()
        port_wrap.addWidget(self.port_combo, 1)
        port_wrap.addWidget(self.refresh_button)
        cg.addLayout(port_wrap, 1, 3)
        cg.addWidget(self.connect_button, 2, 3)
        root.addWidget(conn)

        content = QHBoxLayout()
        content.setSpacing(18)

        left = QFrame()
        left.setObjectName("panel")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(20, 20, 20, 20)
        left_layout.setSpacing(11)
        left_layout.addWidget(self.section_label("PARTICIPANT & SESSION"))

        self.subject_input = QLineEdit()
        self.subject_input.setPlaceholderText("Participant ID (e.g. P001)")
        self.montage_combo = QComboBox()
        self.montage_combo.addItem("Montage 1", "1")
        self.montage_combo.addItem("Montage 2", "2")
        self.montage_combo.addItem("Montage 3 (Custom / Test)", "3")
        self._configure_combo_popup(self.montage_combo)
        self.montage_combo.currentIndexChanged.connect(self.on_montage_changed)

        self.task_combo = QComboBox()
        self.task_combo.addItems(TASKS.keys())
        self._configure_combo_popup(self.task_combo)

        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(10, 3600)
        self.duration_spin.setValue(140)
        self.duration_spin.setFocusPolicy(Qt.StrongFocus)

        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 60)
        self.interval_spin.setValue(5)
        self.interval_spin.setFocusPolicy(Qt.StrongFocus)
        self.interval_spin.valueChanged.connect(self.on_interval_changed)

        left_layout.addWidget(QLabel("Participant ID"))
        left_layout.addWidget(self.subject_input)
        left_layout.addWidget(QLabel("Electrode montage"))
        left_layout.addWidget(self.montage_combo)
        left_layout.addWidget(QLabel("Experimental task"))
        left_layout.addWidget(self.task_combo)

        row = QHBoxLayout()
        row.setSpacing(10)
        col1 = QVBoxLayout()
        col1.setSpacing(4)
        col1.addWidget(QLabel("Duration (s)"))
        col1.addWidget(self.duration_spin)
        col2 = QVBoxLayout()
        col2.setSpacing(4)
        col2.addWidget(QLabel("Cue interval (s)"))
        col2.addWidget(self.interval_spin)
        row.addLayout(col1)
        row.addLayout(col2)
        left_layout.addLayout(row)

        ch_header = QHBoxLayout()
        self.channel_map_section = self.section_label("FIXED CHANNEL MAP")
        ch_header.addWidget(self.channel_map_section)
        ch_header.addStretch()
        left_layout.addLayout(ch_header)

        self.channel_grid_widget = QWidget()
        self.channel_grid_widget.setObjectName("channelGrid")
        self.channel_grid_layout = QGridLayout(self.channel_grid_widget)
        self.channel_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.channel_grid_layout.setHorizontalSpacing(8)
        self.channel_grid_layout.setVerticalSpacing(7)
        left_layout.addWidget(self.channel_grid_widget)

        left_layout.addStretch()
        self.output_label = QLabel(f"Save folder: {self.output_root}")
        self.output_label.setWordWrap(True)
        self.output_label.setObjectName("muted")
        choose_dir = QPushButton("Choose recording folder")
        choose_dir.clicked.connect(self.choose_folder)
        left_layout.addWidget(self.output_label)
        left_layout.addWidget(choose_dir)
        content.addWidget(left, 38)

        right = QFrame()
        right.setObjectName("panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(10)

        cue_header = QHBoxLayout()
        cue_header.addWidget(self.section_label("PARTICIPANT CUE"))
        cue_header.addStretch()
        scale_lbl = QLabel("Scale:")
        scale_lbl.setObjectName("muted")
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(SCALE_OPTIONS_UV)
        self.scale_combo.setObjectName("miniCombo")
        self._configure_combo_popup(self.scale_combo)
        self.scale_combo.currentTextChanged.connect(self.on_scale_changed)
        cue_header.addWidget(scale_lbl)
        cue_header.addWidget(self.scale_combo)
        right_layout.addLayout(cue_header)

        self.task_display = QLabel("SELECT A TASK")
        self.task_display.setObjectName("taskDisplay")
        self.task_display.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.task_display)

        ring_row = QHBoxLayout()
        ring_row.addStretch()
        self.ring = CountdownRing()
        ring_row.addWidget(self.ring)
        ring_row.addStretch()
        right_layout.addLayout(ring_row)

        self.remaining_label = QLabel("02:20")
        self.remaining_label.setObjectName("remaining")
        self.remaining_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.remaining_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        right_layout.addWidget(self.progress)

        self.progress_label = QLabel("Ready · 0 cues")
        self.progress_label.setObjectName("muted")
        self.progress_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.progress_label)

        self.waveform = DemoWaveform()
        right_layout.addWidget(self.waveform, 1)
        content.addWidget(right, 62)
        root.addLayout(content, 1)

        controls = QHBoxLayout()
        self.start_button = QPushButton("▶   Start demo / recording")
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumHeight(54)
        self.start_button.clicked.connect(self.start_session)
        self.stop_button = QPushButton("■   Stop session")
        self.stop_button.setObjectName("danger")
        self.stop_button.setMinimumHeight(50)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_session)
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.setEnabled(False)
        self.disconnect_button.clicked.connect(lambda: self.worker.send("disconnect"))
        controls.addWidget(self.start_button, 2)
        controls.addWidget(self.stop_button, 1)
        controls.addWidget(self.disconnect_button)
        root.addLayout(controls)

        self.status_label = QLabel("Demo mode is selected. Start a simulated session without hardware.")
        self.status_label.setObjectName("status")
        root.addWidget(self.status_label)

        self.setup_note = QLabel(
            "Cyton setup: EEG CH 1–6 → SRB2 · EMG CH 7–8 → differential IN+/IN− · Verify electrode wiring and signal quality before each participant."
        )
        self.setup_note.setObjectName("muted")
        self.setup_note.setAlignment(Qt.AlignCenter)
        root.addWidget(self.setup_note)

        self.demo_checkbox = QCheckBox("Demo mode — simulated signals, no board required")
        self.demo_checkbox.setChecked(True)
        self.demo_checkbox.setObjectName("demoCheck")
        root.addWidget(self.demo_checkbox)

        font_stack = '"Segoe UI", "Helvetica Neue", Arial, sans-serif'

        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: #0d171d;
                color: #eaf3f5;
                font-family: {font_stack};
                font-size: 13px;
            }}
            QLabel, QWidget#channelGrid {{
                background: transparent;
            }}
            QScrollArea, QScrollArea > QWidget > QWidget {{
                background-color: #0d171d;
                border: 0;
            }}
            QFrame#panel {{
                background-color: #14252d;
                border: 1px solid #29434d;
                border-radius: 20px;
            }}
            QFrame#waveform {{
                background-color: #0d171d;
                border: 1px solid #2b414b;
                border-radius: 12px;
            }}
            QFrame#countdownRing {{
                background: transparent;
                border: none;
            }}
            QLabel#brand {{
                color: #55d4df;
                font-family: {font_stack};
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 2.5px;
            }}
            QLabel#pageTitle {{
                font-family: {font_stack};
                font-size: 32px;
                font-weight: 700;
                color: #f2f8f9;
            }}
            QLabel#muted {{
                color: #9cb0b8;
                font-size: 12px;
            }}
            QLabel#section {{
                color: #66cbd4;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1.4px;
            }}
            QLabel#connected {{
                color: #70dfa9;
                font-weight: 700;
            }}
            QLabel#disconnected {{
                color: #f2aa75;
                font-weight: 700;
            }}
            QLabel#taskDisplay {{
                color: #62d4df;
                font-size: 20px;
                font-weight: 700;
                letter-spacing: 1.2px;
                padding: 8px;
                background-color: #0e1c23;
                border: 1px solid #253e48;
                border-radius: 12px;
            }}
            QLabel#countNumber {{
                font-family: {font_stack};
                font-size: 64px;
                font-weight: 700;
                color: #f5fbfc;
                background: transparent;
            }}
            QLabel#ringCaption {{
                color: #9cb0b8;
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 1.5px;
                background: transparent;
            }}
            QLabel#remaining {{
                font-family: {font_stack};
                font-size: 34px;
                font-weight: 700;
                letter-spacing: 1.5px;
                color: #f2f8f9;
            }}
            QLabel#status {{
                color: #c4d4d9;
                padding: 11px 15px;
                background-color: #14252d;
                border: 1px solid #29434d;
                border-radius: 13px;
            }}
            QCheckBox#demoCheck {{
                color: #6e838c;
                font-size: 11px;
                font-weight: 500;
                padding: 2px 4px;
                background: transparent;
            }}
            QCheckBox#demoCheck:checked {{
                color: #9cb0b8;
            }}
            QLineEdit, QComboBox, QSpinBox {{
                background-color: #0e1b22;
                border: 1px solid #34515c;
                border-radius: 11px;
                padding: 9px 12px;
                color: #f2f8f9;
                min-height: 20px;
                selection-background-color: #168f9e;
            }}
            QComboBox#miniCombo {{
                padding: 4px 24px 4px 10px;
                min-height: 18px;
                border-radius: 8px;
                font-size: 11px;
            }}
            QComboBox#chTypeCombo {{
                padding: 2px 18px 2px 6px;
                min-height: 16px;
                border-radius: 6px;
                font-size: 11px;
                font-weight: 700;
                background-color: #13242d;
                border: 1px solid #2a4550;
            }}
            QComboBox#chTypeCombo:disabled {{
                color: #5b7078;
                background-color: #0d181e;
                border-color: #1e3139;
            }}
            QComboBox#chTypeCombo::drop-down {{
                width: 16px;
            }}
            QComboBox#chTypeCombo::down-arrow {{
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #9cb0b8;
                margin-right: 5px;
            }}
            QLineEdit:hover, QComboBox:hover, QSpinBox:hover,
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
                border-color: #20afc2;
            }}
            QComboBox {{
                padding-right: 28px;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 24px;
                border: none;
                background: transparent;
            }}
            QComboBox::down-arrow {{
                width: 0;
                height: 0;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 6px solid #9cb0b8;
                margin-right: 8px;
            }}
            QComboBox QAbstractItemView, QListView#comboPopup {{
                background-color: #102028;
                color: #eaf3f5;
                border: 1px solid #34515c;
                border-radius: 10px;
                padding: 4px;
                outline: none;
                selection-background-color: #16a4b5;
                selection-color: #07191d;
            }}
            QComboBox QAbstractItemView::item {{
                min-height: 28px;
                padding: 5px 8px;
                border-radius: 7px;
            }}
            QComboBox QAbstractItemView::item:hover {{
                background-color: #1d3540;
                color: #f5fbfc;
            }}
            QComboBox QAbstractItemView::item:selected {{
                background-color: #16a4b5;
                color: #07191d;
                font-weight: 600;
            }}
            QSpinBox {{
                padding-right: 26px;
            }}
            QSpinBox::up-button, QSpinBox::down-button {{
                subcontrol-origin: border;
                width: 20px;
                background-color: #162933;
                border-left: 1px solid #2b444f;
            }}
            QSpinBox::up-button {{
                subcontrol-position: top right;
                border-top-right-radius: 10px;
                border-bottom: 1px solid #253b45;
            }}
            QSpinBox::down-button {{
                subcontrol-position: bottom right;
                border-bottom-right-radius: 10px;
            }}
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
                background-color: #223f4d;
            }}
            QSpinBox::up-arrow {{
                width: 0;
                height: 0;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-bottom: 5px solid #9cb0b8;
            }}
            QSpinBox::down-arrow {{
                width: 0;
                height: 0;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #9cb0b8;
            }}
            QFrame#chCard {{
                background-color: #0e1b22;
                border: 1px solid #263e48;
                border-radius: 10px;
            }}
            QFrame#chCardDisabled {{
                background-color: #0b1419;
                border: 1px solid #1b2c34;
                border-radius: 10px;
            }}
            QLabel#chTag {{
                color: #8aa2ac;
                font-size: 11px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#chName {{
                background: transparent;
                border: none;
                padding: 3px 4px;
                font-size: 12px;
                font-weight: 600;
                color: #f2f8f9;
            }}
            QLineEdit#chNameEdit {{
                background-color: #13242d;
                border: 1px solid #2a4550;
                border-radius: 6px;
                padding: 2px 6px;
                min-height: 16px;
                font-size: 12px;
                font-weight: 600;
                color: #f2f8f9;
            }}
            QLineEdit#chNameEdit:disabled {{
                color: #5b7078;
                background-color: #0d181e;
                border-color: #1e3139;
            }}
            QCheckBox#chCheck {{
                background: transparent;
                spacing: 0px;
            }}
            QPushButton {{
                background-color: #223943;
                color: #eaf5f6;
                border: 1px solid #3c5964;
                border-radius: 12px;
                padding: 11px 16px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: #2b4a55;
            }}
            QPushButton:disabled {{
                color: #71838a;
                background-color: #1b2b32;
                border-color: #263b44;
            }}
            QPushButton#miniBtn {{
                padding: 4px 10px;
                border-radius: 8px;
                font-size: 11px;
            }}
            QPushButton#primary {{
                background-color: #16a4b5;
                color: #07191d;
                border: none;
                font-weight: 700;
                border-radius: 14px;
            }}
            QPushButton#primary:hover {{
                background-color: #39c3d0;
            }}
            QPushButton#danger {{
                background-color: #67323b;
                border: 1px solid #a94e59;
                border-radius: 12px;
            }}
            QProgressBar {{
                background-color: #0e1a20;
                border: none;
                border-radius: 6px;
                height: 10px;
            }}
            QProgressBar::chunk {{
                background-color: #20afc2;
                border-radius: 6px;
            }}
            QScrollBar:vertical {{
                background: #0d171d;
                width: 12px;
                margin: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: #34515c;
                border-radius: 6px;
                min-height: 28px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            QScrollBar:horizontal {{
                background: #0d171d;
                height: 12px;
                margin: 4px;
            }}
            QScrollBar::handle:horizontal {{
                background: #34515c;
                border-radius: 6px;
                min-width: 28px;
            }}
        """)

    def on_scale_changed(self, mode: str):
        self.waveform.set_scale_mode(mode)

    def is_custom_montage(self) -> bool:
        return hasattr(self, "montage_combo") and self.montage_combo.currentData() == "3"

    def get_effective_channel_enabled(self) -> list[bool]:
        if self.is_custom_montage():
            return list(self.channel_enabled)
        return [True] * 8

    def get_effective_channel_types(self) -> list[str]:
        if self.is_custom_montage():
            return list(self.channel_types)
        return list(DEFAULT_CUSTOM_TYPES)

    def get_effective_channel_srb2(self) -> list[bool]:
        """Return True for EEG (referential via SRB2), False for EMG (bipolar IN+/IN-)."""
        return [modality == "EEG" for modality in self.get_effective_channel_types()]

    def get_active_channel_indices(self) -> list[int]:
        flags = self.get_effective_channel_enabled()
        return [i for i, enabled in enumerate(flags) if enabled]

    def get_channel_labels(self) -> list[str]:
        montage_id = str(self.montage_combo.currentData() if hasattr(self, "montage_combo") else "1")
        if montage_id == "3":
            if self.channel_name_edits:
                return [
                    edit.text().strip() or f"CH {idx + 1}"
                    for idx, edit in enumerate(self.channel_name_edits)
                ]
            return list(self.custom_labels)
        return list(MONTAGE_CHANNELS.get(montage_id, MONTAGE_CHANNELS["1"]))

    def get_active_channel_labels(self) -> list[str]:
        all_labels = self.get_channel_labels()
        return [all_labels[i] for i in self.get_active_channel_indices()]

    def get_active_channel_colors(self) -> list[str]:
        return [
            DemoWaveform.PALETTE[i % len(DemoWaveform.PALETTE)]
            for i in self.get_active_channel_indices()
        ]

    def _update_setup_note(self):
        if self.is_custom_montage():
            self.setup_note.setText(
                "Custom test setup: EEG channels → SRB2 (referential) · EMG channels → differential IN+/IN− (bipolar) · Verify electrode wiring before testing."
            )
        else:
            self.setup_note.setText(
                "Cyton setup: EEG CH 1–6 → SRB2 · EMG CH 7–8 → differential IN+/IN− · Verify electrode wiring and signal quality before each participant."
            )

    def rebuild_channel_inputs(self, count: int = 8, hardware_mode: bool = False):
        """Render the 8-channel map (fixed labels for Montages 1-2; toggleable/EEG-EMG selectable/editable for Montage 3)."""
        while self.channel_grid_layout.count():
            item = self.channel_grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.channel_label_widgets.clear()
        self.channel_checkboxes.clear()
        self.channel_type_combos.clear()
        self.channel_name_edits.clear()
        self.channel_cards.clear()

        custom = self.is_custom_montage()
        self.channel_map_section.setText("CUSTOM CHANNEL MAP (EEG = REF · EMG = BIPOLAR)" if custom else "FIXED CHANNEL MAP")
        self._update_setup_note()

        labels = self.get_channel_labels()
        cols = 2
        for idx, channel_name in enumerate(labels):
            row_idx = idx // cols
            col_idx = idx % cols
            enabled = self.channel_enabled[idx] if custom else True
            color_hex = DemoWaveform.PALETTE[idx % len(DemoWaveform.PALETTE)] if enabled else "#465860"

            card = QFrame()
            card.setObjectName("chCard" if enabled else "chCardDisabled")
            card_lay = QHBoxLayout(card)
            card_lay.setContentsMargins(7, 4, 6, 4)
            card_lay.setSpacing(5)

            if custom:
                cb = QCheckBox()
                cb.setObjectName("chCheck")
                cb.setChecked(enabled)
                cb.setEnabled(not self.session_active)
                cb.toggled.connect(lambda checked, ch_idx=idx: self._on_channel_toggled(ch_idx, checked))
                card_lay.addWidget(cb)
                self.channel_checkboxes.append(cb)

            dot = QLabel("●")
            dot.setStyleSheet(f"color: {color_hex}; font-size: 10px; background: transparent;")
            tag = QLabel(f"CH {idx + 1}")
            tag.setObjectName("chTag")
            card_lay.addWidget(dot)
            card_lay.addWidget(tag)

            if custom:
                type_combo = QComboBox()
                type_combo.setObjectName("chTypeCombo")
                type_combo.addItem("EEG", "EEG")
                type_combo.addItem("EMG", "EMG")
                type_combo.setCurrentIndex(0 if self.channel_types[idx] == "EEG" else 1)
                type_combo.setToolTip("EEG = Referential (SRB2 enabled) · EMG = Bipolar (IN+/IN− differential)")
                type_combo.setEnabled(enabled and not self.session_active)
                self._configure_combo_popup(type_combo)
                type_combo.currentIndexChanged.connect(
                    lambda _i, ch_idx=idx, box=type_combo: self._on_channel_type_changed(ch_idx, box.currentData())
                )
                card_lay.addWidget(type_combo)
                self.channel_type_combos.append(type_combo)

                edit = QLineEdit(channel_name)
                edit.setObjectName("chNameEdit")
                edit.setPlaceholderText(f"CH {idx + 1}")
                edit.setEnabled(enabled and not self.session_active)
                edit.textChanged.connect(lambda text, ch_idx=idx: self._on_custom_label_changed(ch_idx, text))
                card_lay.addWidget(edit, 1)
                self.channel_name_edits.append(edit)
            else:
                name = QLabel(channel_name)
                name.setObjectName("chName")
                card_lay.addWidget(name, 1)
                self.channel_label_widgets.append(name)

            self.channel_grid_layout.addWidget(card, row_idx, col_idx)
            self.channel_cards.append(card)

        self.waveform.set_channels(
            self.get_active_channel_labels(),
            hardware_mode=hardware_mode,
            colors=self.get_active_channel_colors(),
        )

    def _on_channel_toggled(self, idx: int, checked: bool):
        if not checked and sum(self.channel_enabled) <= 1:
            self.channel_checkboxes[idx].blockSignals(True)
            self.channel_checkboxes[idx].setChecked(True)
            self.channel_checkboxes[idx].blockSignals(False)
            self.set_status("At least one channel must remain enabled.", "warning")
            return

        self.channel_enabled[idx] = checked
        self.rebuild_channel_inputs(8, hardware_mode=self.connected)
        if self.connected and not self.session_active:
            self.worker.send(
                "configure_channels",
                channel_enabled=self.get_effective_channel_enabled(),
                channel_srb2=self.get_effective_channel_srb2(),
            )

    def _on_channel_type_changed(self, idx: int, modality: str):
        if modality not in ("EEG", "EMG"):
            return
        self.channel_types[idx] = modality

        # Auto-swap untouched default placeholder names between CH N and EMG N
        current_label = self.custom_labels[idx].strip()
        default_eeg = f"CH {idx + 1}"
        default_emg = f"EMG {idx + 1}"
        if modality == "EMG" and current_label == default_eeg:
            self.custom_labels[idx] = default_emg
            if idx < len(self.channel_name_edits):
                self.channel_name_edits[idx].setText(default_emg)
        elif modality == "EEG" and current_label == default_emg:
            self.custom_labels[idx] = default_eeg
            if idx < len(self.channel_name_edits):
                self.channel_name_edits[idx].setText(default_eeg)

        if self.connected and not self.session_active:
            self.worker.send(
                "configure_channels",
                channel_enabled=self.get_effective_channel_enabled(),
                channel_srb2=self.get_effective_channel_srb2(),
            )
        else:
            mode_desc = "Referential (SRB2)" if modality == "EEG" else "Bipolar (IN+/IN−)"
            self.set_status(f"CH {idx + 1} set to {modality} — {mode_desc}", "info")

    def _on_custom_label_changed(self, idx: int, text: str):
        self.custom_labels[idx] = text.strip() or f"CH {idx + 1}"
        self.waveform.set_labels(
            self.get_active_channel_labels(),
            colors=self.get_active_channel_colors(),
        )

    def on_montage_changed(self, _index: int = 0):
        self.rebuild_channel_inputs(8, hardware_mode=self.connected)
        if self.connected and not self.session_active:
            self.worker.send(
                "configure_channels",
                channel_enabled=self.get_effective_channel_enabled(),
                channel_srb2=self.get_effective_channel_srb2(),
            )

    def on_interval_changed(self, value: int):
        if not self.session_active:
            self.ring.set_state(value, 1.0, active=False)

    def section_label(self, text):
        label = QLabel(text)
        label.setObjectName("section")
        return label

    def refresh_ports(self):
        current = self.port_combo.currentText()
        self.port_combo.clear()
        ports = []
        if list_ports:
            ports = [p.device for p in list_ports.comports()]
        self.port_combo.addItems(ports)
        if current:
            self.port_combo.setCurrentText(current)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose recording folder", str(self.output_root))
        if folder:
            self.output_root = Path(folder)
            self.output_label.setText(f"Save folder: {self.output_root}")

    def connect_board(self):
        if self.connected:
            return
        board = self.board_combo.currentText()
        port = self.port_combo.currentText().strip()
        if not port:
            QMessageBox.warning(self, "Serial port required",
                                "Choose the OpenBCI dongle's serial port. Connect the dongle before refreshing ports.")
            return
        self.connect_button.setEnabled(False)
        self.set_status("Connecting and applying the EEG/EMG channel & reference setup…", "info")
        self.worker.send(
            "connect",
            board_label=board,
            port=port,
            channel_enabled=self.get_effective_channel_enabled(),
            channel_srb2=self.get_effective_channel_srb2(),
        )

    def on_connected(self, value: bool, num_channels: int = 8):
        self.connected = value
        if value:
            self.demo_checkbox.setChecked(False)
            self.rebuild_channel_inputs(8, hardware_mode=True)
        else:
            self.rebuild_channel_inputs(8, hardware_mode=False)

        self.connection_badge.setText("●  CONNECTED" if value else "●  DISCONNECTED")
        self.connection_badge.setObjectName("connected" if value else "disconnected")
        self.connection_badge.style().unpolish(self.connection_badge)
        self.connection_badge.style().polish(self.connection_badge)
        self.connect_button.setEnabled(not value)
        self.disconnect_button.setEnabled(value)
        self.board_combo.setEnabled(not value)
        self.port_combo.setEnabled(not value)
        self.refresh_button.setEnabled(not value)
        self.start_button.setEnabled((value or self.demo_checkbox.isChecked()) and not self.session_active)

    def on_board_samples(self, chunk: list[list[float]]):
        if not self.demo_active:
            active_indices = self.get_active_channel_indices()
            filtered_chunk = [chunk[i] for i in active_indices if i < len(chunk)]
            if filtered_chunk:
                self.waveform.push_chunk(filtered_chunk)

    def _paths_for_session(self):
        subject = safe_name(self.subject_input.text())
        task = safe_name(self.task_combo.currentText())
        montage = self.montage_combo.currentData() or "1"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = self.output_root / subject / datetime.now().strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{task}_montage_{montage}_{stamp}"
        return folder / f"{stem}.txt", folder / f"{stem}_events.csv", folder / f"{stem}_metadata.json"

    def on_demo_toggled(self, enabled):
        if self.session_active:
            self.demo_checkbox.setChecked(self.demo_active)
            return
        if enabled and not self.connected:
            self.rebuild_channel_inputs(8, hardware_mode=False)
        self.start_button.setEnabled(bool(enabled or self.connected))
        self.set_status("Demo mode selected — no board connection needed." if enabled
                        else "Hardware mode selected — connect the Cyton board.", "info")

    def update_demo_data(self):
        if not self.demo_active or not self.session_active:
            return
        t = self.demo_sample_index / 250.0
        n_chs = 8
        enabled_flags = self.get_effective_channel_enabled()
        types = self.get_effective_channel_types()
        values = []
        for ch in range(n_chs):
            if not enabled_flags[ch]:
                values.append(0.0)
                continue
            noise = random.uniform(-0.16, 0.16)
            if types[ch] == "EMG":
                # Higher-frequency bursty trace for simulated EMG channels
                signal = 0.35 * math.sin(2 * math.pi * (32 + ch * 5) * t + ch) + noise * 1.4
            else:
                signal = 0.52 * math.sin(2 * math.pi * (8 + ch * 2) * t + ch) + noise
            if self.task_name == "Eye Blinks" and int(t) % 5 == 0 and (t % 5) < 0.45:
                signal += 1.2 * math.exp(-((t % 5) - 0.18) ** 2 / 0.012)
            values.append(signal)

        active_values = [values[i] for i in self.get_active_channel_indices()]
        self.waveform.push(active_values, hardware_mode=False)

        if self.demo_file:
            row_str = format_openbci_row(
                sample_idx=float(self.demo_sample_index % 256),
                exg_vals=[round(v * 50.0, 6) for v in values],
                accel_vals=[0.0, 0.0, 1.0],
                other_vals=[],
                analog_vals=[],
                ts_val=time.time(),
                marker_val=0.0,
            )
            self.demo_file.write(row_str + "\n")
        self.demo_sample_index += 10

    def _set_channel_controls_locked(self, locked: bool):
        for idx, cb in enumerate(self.channel_checkboxes):
            cb.setEnabled(not locked)
        for idx, box in enumerate(self.channel_type_combos):
            box.setEnabled((not locked) and self.channel_enabled[idx])
        for idx, edit in enumerate(self.channel_name_edits):
            edit.setEnabled((not locked) and self.channel_enabled[idx])

    def start_session(self):
        use_demo = self.demo_checkbox.isChecked()
        if not use_demo and not self.connected:
            QMessageBox.warning(self, "Board not connected", "Connect the OpenBCI Cyton or select Demo mode.")
            return
        if self.session_active:
            return
        if not self.subject_input.text().strip():
            QMessageBox.warning(self, "Participant ID required", "Enter a non-identifying participant code.")
            return

        data_path, events_path, meta_path = self._paths_for_session()
        board_label = "SIMULATED (no hardware)" if use_demo else self.board_combo.currentText()
        channel_labels = self.get_channel_labels()
        enabled_flags = self.get_effective_channel_enabled()
        channel_types = self.get_effective_channel_types()
        srb2_flags = self.get_effective_channel_srb2()
        active_indices = self.get_active_channel_indices()
        active_labels = self.get_active_channel_labels()

        self.current_data_path = data_path
        self.current_events_path = events_path
        self.meta_path = meta_path
        self.events_file = events_path.open("w", newline="", encoding="utf-8")
        self.events_writer = csv.writer(self.events_file)
        self.events_writer.writerow(["elapsed_seconds", "event", "task", "cue_number"])

        self.session_meta = {
            "participant_id": self.subject_input.text().strip(),
            "task": self.task_combo.currentText(),
            "montage": self.montage_combo.currentData() or "1",
            "board": board_label,
            "sampling frequency": "250 Hz",
            "channel_labels": channel_labels,
            "channel_types": channel_types,
            "active_channel_indices": active_indices,
            "active_channel_labels": active_labels,
            "channel_reference": {
                "EEG_channels": "Referential: SRB2 enabled (common reference)",
                "EMG_channels": "Bipolar / differential: SRB2 disabled and SRB1 disconnected; IN- is the channel's second/bipolar input",
                "hardware_applied": not use_demo,
            },
            "hardware_channel_configuration": [
                {
                    "channel": channel,
                    "enabled": enabled_flags[channel - 1],
                    "modality": channel_types[channel - 1],
                    "reference_mode": "referential (SRB2)" if srb2_flags[channel - 1] else "bipolar (IN+/IN-)",
                    "gain": 24,
                    "input_mode": "normal electrode input" if enabled_flags[channel - 1] else "powered down",
                    "bias_included": enabled_flags[channel - 1],
                    "srb2_enabled": enabled_flags[channel - 1] and srb2_flags[channel - 1],
                    "srb1_enabled": False,
                }
                for channel in range(1, 9)
            ],
            "simulated_data": bool(use_demo),
            "duration_seconds": self.duration_spin.value(),
            "cue_interval_seconds": self.interval_spin.value(),
            "expected_cues": (self.duration_spin.value() + self.interval_spin.value() - 1) // self.interval_spin.value(),
            "recording_started_local": datetime.now().astimezone().isoformat(),
            "data_file": str(data_path),
            "events_file": str(events_path),
            "data_format": "SIMULATED OpenBCI Raw EXG Data (.txt)" if use_demo else "OpenBCI Raw EXG Data (.txt)",
            "note": (
                "SIMULATED DATA ONLY — not acquired from electrodes or an OpenBCI board."
                if use_demo
                else "Saved in OpenBCI GUI Raw EXG .txt format (Sample Index, EXG Channels, Accel, Other, Analog, Timestamp, Marker Channel, Timestamp Formatted)."
            ),
        }
        self.meta_path.write_text(json.dumps(self.session_meta, indent=2), encoding="utf-8")

        self.session_active = True
        self.session_start = time.monotonic()
        self.last_cue_index = -1
        self.cue_count = 0
        self.duration = self.duration_spin.value()
        self.interval = self.interval_spin.value()
        self.task_name = self.task_combo.currentText()
        self.task_display.setText(TASKS[self.task_name])
        self.ring.set_state(self.interval, 1.0, active=True)
        self.remaining_label.setText(self._format_time(self.duration))
        self.progress.setValue(0)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.connect_button.setEnabled(False)
        self.montage_combo.setEnabled(False)
        self._set_channel_controls_locked(True)
        self.tick.start()
        self._emit_cue(0.0)
        self.demo_active = use_demo
        if use_demo:
            self.demo_file = data_path.open("w", newline="\n", encoding="utf-8")
            for line in format_openbci_txt_header(len(channel_labels), 250, board_label):
                self.demo_file.write(line + "\n")
            self.demo_sample_index = 0
            self.demo_timer.start()
            self.set_status(f"DEMO ONLY — simulated data saving to {data_path}", "warning")
        else:
            self.worker.send("start_recording", data_path=str(data_path))

    def _emit_cue(self, elapsed):
        self.cue_count += 1
        self.last_cue_index = int(elapsed // self.interval)
        self.events_writer.writerow([f"{elapsed:.3f}", "TASK_CUE", self.task_name, self.cue_count])
        self.events_file.flush()
        self.progress_label.setText(f"Cue {self.cue_count} · every {self.interval} seconds")
        self.task_display.setText(TASKS[self.task_name])

    def update_session(self):
        if not self.session_active:
            return
        elapsed = time.monotonic() - self.session_start
        remaining = max(0.0, self.duration - elapsed)
        self.remaining_label.setText(self._format_time(remaining))
        progress = min(1.0, elapsed / self.duration)
        self.progress.setValue(int(progress * 1000))
        if elapsed >= self.duration:
            self.ring.set_state(0, 0.0, active=False)
            self.stop_session(completed=True)
            return

        next_index = int(elapsed // self.interval)
        if next_index > self.last_cue_index:
            self._emit_cue(elapsed)

        into_interval = elapsed - (next_index * self.interval)
        frac_left = max(0.0, 1.0 - (into_interval / self.interval))
        secs_left = max(1, int(math.ceil(self.interval - into_interval)))
        self.ring.set_state(secs_left, frac_left, active=True)

    @staticmethod
    def _format_time(seconds):
        total = max(0, int(seconds + 0.999))
        return f"{total // 60:02d}:{total % 60:02d}"

    def stop_session(self, completed=False):
        if not self.session_active:
            return
        elapsed = min(self.duration, time.monotonic() - self.session_start)
        self.tick.stop()
        self.session_active = False
        self.demo_timer.stop()
        if self.demo_active:
            if self.demo_file:
                self.demo_file.flush()
                self.demo_file.close()
            self.demo_file = None
            self.demo_active = False
        else:
            self.worker.send("stop_recording")
        if self.events_file:
            self.events_file.flush()
            self.events_file.close()
            self.events_file = None
        self.session_meta["recording_ended_local"] = datetime.now().astimezone().isoformat()
        self.session_meta["actual_duration_seconds"] = round(elapsed, 3)
        self.session_meta["cue_count"] = self.cue_count
        self.session_meta["completed_normally"] = bool(completed)
        self.meta_path.write_text(json.dumps(self.session_meta, indent=2), encoding="utf-8")
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(self.connected or self.demo_checkbox.isChecked())
        self.connect_button.setEnabled(not self.connected)
        self.montage_combo.setEnabled(True)
        self._set_channel_controls_locked(False)
        self.ring.set_state(0 if completed else self.interval,
                            0.0 if completed else 1.0,
                            active=False)
        self.task_display.setText("SESSION COMPLETE" if completed else "SESSION STOPPED")
        self.progress_label.setText(f"{self.cue_count} cues recorded")
        prefix = "SIMULATED session" if self.session_meta.get("simulated_data") else "Session"
        self.set_status(f"{prefix} {'completed' if completed else 'stopped'} · {self.current_data_path}", "success")

    def on_recording_started(self, path):
        self.set_status(f"Recording to {path}", "success")

    def on_recording_stopped(self, path):
        pass

    def set_status(self, message, severity="info"):
        self.status_label.setText(message)

    def show_error(self, message):
        self.set_status(f"Error: {message}", "error")
        QMessageBox.critical(self, "Acquisition error", message)
        self.connect_button.setEnabled(not self.connected)

    def closeEvent(self, event):
        if self.session_active:
            self.stop_session(completed=False)
        self.worker.shutdown()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OpenBCI Acquisition")
    wheel_filter = NoWheelFilter(app)
    app.installEventFilter(wheel_filter)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()