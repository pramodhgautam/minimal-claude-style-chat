# CUDA Python Basics

This example uses Numba to launch a simple CUDA kernel from Python on your NVIDIA GeForce MX330.

The repository now also includes a small Flask web app that gives you a Claude-style local chat UI for your Ollama models.

## Why this stack

- The MX330 is a CUDA-capable NVIDIA GPU.
- Your system already has a working NVIDIA driver (`nvidia-smi` reports CUDA 12.2).
- For a first example, Numba is the smallest Python path to writing and launching a CUDA kernel.

## Files

- `vector_add.py`: adds two `float32` arrays on the GPU and validates the result on the CPU.
- `matrix_add.py`: adds two `float32` matrices on the GPU using a 2D CUDA grid.
- `image_invert.py`: loads a grayscale image from disk, inverts it on the GPU, validates the pixels, and saves the output.
- `app.py`: Flask server for the local Ollama chat UI.
- `templates/index.html`: single-page chat interface.
- `static/app.js`: browser-side chat logic with streamed responses.
- `static/style.css`: styling for the chat interface.
- `requirements.txt`: Python dependencies for the example.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Make sure Ollama is installed and running locally before starting the web app.

## Run

```bash
python image_invert.py
python vector_add.py
python matrix_add.py
python image_invert.py input.png output.png
```

To run the web app:

```bash
source .venv/bin/activate
python app.py
```

Then open `http://127.0.0.1:8000` in your browser.

The model picker is populated from Ollama when possible, with these local models as the default fallback list:

- `gpt-oss:20b`
- `qwen2.5-coder:1.5b-base`
- `qwen2.5-coder:14b`
- `qwen2.5-coder:1.5b`
- `deepseek-coder:latest`

Expected output will include the GPU name, compute capability, kernel runtime, and `Validation passed.`

For the image example, running `python image_invert.py` with no arguments creates `sample_input.png` automatically and writes `sample_output.png`. Any common image file also works; the script converts it to grayscale before launching the CUDA kernel, so you can point it at a photo or screenshot and inspect the saved output image.

## Notes

- This project only needs the NVIDIA driver and Python packages for the example shown here.
- If `cuda.is_available()` is false, re-check the active Python environment and that the NVIDIA driver is loaded.# minimal-claude-style-chat
