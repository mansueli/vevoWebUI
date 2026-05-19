# Vevo 2 WebUI
Browser-based WebUI for Amphion Vevo 2: https://github.com/open-mmlab/Amphion

The default launch path now opens a Gradio WebUI for [Vevo 2](https://huggingface.co/RMSnow/Vevo2).

## Installation
- Clone this repository and `cd` to the top level.
- Create and activate python virtual environment:
  - `python -m venv venv`
  - `source venv/bin/activate` or `venv\Scripts\activate.bat`
- Install pytorch using the recommended command from the website:
  - https://pytorch.org/
- Install the dependencies:
  - `pip install -r requirements.txt`
- Run the app (current working directory needs to be the top level of the repo):
  - `python app.py`
- Note that `espeak-ng` may still be required for text-to-phoneme paths. For more information, see the main Amphion repository.

## System Dependencies

- PyTorch: install a CUDA/ROCm/CPU build that matches your system from https://pytorch.org/.
- `espeak-ng`: may be required for text-to-phoneme paths in parts of the Amphion stack.
- `ffmpeg`: recommended for robust audio decoding across formats.

## Model Download And Hardware Notes

- First run downloads `RMSnow/Vevo2` checkpoints into `ckpts/Vevo2`.
- Current on-disk checkpoint size is approximately 10 GB.
- Inference speed and memory vary by task and audio length.
- Practical guidance:
  - GPU strongly recommended for interactive usage.
  - For long FM inputs, enable chunking in the WebUI (15s chunks).
  - If memory is tight, reduce flow-matching steps and process shorter clips.

### Pinokio Install
In Pinokio, select "Download from URL" and use this:\
https://github.com/chameleon-ai/vevo-pinokio

## Vevo 2 WebUI

The WebUI currently exposes the core Vevo 2 flows:

- FM voice conversion
- TTS
- Editing
- Singing style conversion
- Melody control

Long FM-based audio is supported through chunked processing (15s chunks) to preserve full-length output timing while avoiding single-pass long-context instability.

## Launch Options

Run with custom host/port:

```bash
python app.py --host 0.0.0.0 --port 7860
```

Create a Gradio share link:

```bash
python app.py --share
```

## CLI Smoke Tests

Run end-to-end backend smoke checks:

```bash
python3 scripts/vevo2_smoke_test.py fm --steps 4 --output-dir ./output/vevo2-phase5-smoke
python3 scripts/vevo2_smoke_test.py editing --output-dir ./output/vevo2-phase5-smoke
python3 - <<'PY'
from pathlib import Path
from vevo2_backend import ensure_output_dir, get_default_phase1_smoke_inputs, load_vevo2_pipeline, run_tts_inference

out = ensure_output_dir('./output/vevo2-phase5-smoke')
defaults = get_default_phase1_smoke_inputs()
pipeline = load_vevo2_pipeline(include_ar=True)

print(run_tts_inference(
  pipeline,
  target_text='Phase five smoke test for text to singing.',
  ref_wav_path=str(defaults['fm_reference']),
  ref_text='It is an ancient mariner, and he stoppeth one of three.',
  output_path=out / 'tts-smoke.wav',
))
PY
```

Generated smoke outputs:

- `output/vevo2-phase5-smoke/fm-smoke.wav`
- `output/vevo2-phase5-smoke/editing-smoke.wav`
- `output/vevo2-phase5-smoke/tts-smoke.wav`
