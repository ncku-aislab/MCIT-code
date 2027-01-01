# Real-Time MCIT

This folder contains the real-time MCIT demo scripts, the pose-inference workflow, a Polar H10 BLE connection test, and a helper script for packaging the app as a Windows executable.

## Contents

- `demo/`: real-time UI, camera capture, pose inference, timing, recording, and experiment-control scripts.
- `connnect_test.py`: standalone Polar H10 heart-rate BLE connection logger.
- `package.py`: PyInstaller helper for building a single-file Windows executable.
- `requirements.txt`: Python dependencies for the reference Windows environment.

## Environment

The scripts are Windows-oriented. Python 3.10 is recommended because that is the version used by the reference environment.

```powershell
conda create -n mcit_real_time python=3.10
conda activate mcit_real_time
pip install -r requirements.txt
```

The default dependency set uses GPU-enabled ONNX Runtime and CUDA PyTorch wheels because the reference environment used CUDA builds. If the target machine does not have a compatible NVIDIA/CUDA setup, replace `onnxruntime-gpu` with `onnxruntime` and install the matching CPU PyTorch build.

FFmpeg is also required as a system executable for video recording. Install FFmpeg separately and make sure `ffmpeg` is available on `PATH`.

## Running The Demo

Run commands from this folder so the relative model path resolves correctly:

```powershell
cd real_time
python demo/start.py
```

The demo expects:

- A working camera or virtual camera device.
- An approved ONNX pose model supplied separately at `saved_model_192x256/model_float32.onnx`.
- Optional Polar H10 access over Bluetooth for heart-rate logging.
- FFmpeg on `PATH` if recording is enabled.

## Polar H10 Test

Use the standalone BLE script to confirm Polar H10 discovery and heart-rate notifications before running the full demo:

```powershell
cd real_time
python connnect_test.py
```

The script writes heart-rate samples to `heart_rate_log.csv` in the current working directory.

## Packaging

`package.py` builds `demo/start.py` and bundles the `demo/` and `saved_model_192x256/` folders:

```powershell
cd real_time
python package.py
```

Before packaging, place the approved pose model at the path above and install PyInstaller:

```powershell
pip install pyinstaller
```
