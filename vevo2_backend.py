from functools import lru_cache
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import torch
from huggingface_hub import snapshot_download
from scipy.io.wavfile import write as wav_write


REPO_ROOT = Path(__file__).resolve().parent
AMPHION_ROOT = REPO_ROOT / "Amphion"
if str(AMPHION_ROOT) not in sys.path:
    sys.path.append(str(AMPHION_ROOT))

from models.svc.vevo2.vevo2_utils import Vevo2InferencePipeline, save_audio


VEVO2_REPO_ID = "RMSnow/Vevo2"
VEVO2_CACHE_DIR = REPO_ROOT / "ckpts" / "Vevo2"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output"
DEFAULT_MAX_FM_CHUNK_SECONDS = 15.0


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def download_vevo2_checkpoints(local_dir=None):
    target_dir = Path(local_dir) if local_dir is not None else VEVO2_CACHE_DIR
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=VEVO2_REPO_ID,
            repo_type="model",
            local_dir=str(target_dir),
            resume_download=True,
        )
    )


def build_pipeline_paths(local_dir):
    return {
        "content_style_tokenizer_ckpt_path": local_dir / "tokenizer" / "contentstyle_fvq16384_12.5hz",
        "prosody_tokenizer_ckpt_path": local_dir / "tokenizer" / "prosody_fvq512_6.25hz",
        "ar_cfg_path": local_dir / "contentstyle_modeling" / "posttrained" / "amphion_config.json",
        "ar_ckpt_path": local_dir / "contentstyle_modeling" / "posttrained",
        "fmt_cfg_path": local_dir / "acoustic_modeling" / "fm_emilia101k_singnet7k_repa" / "config.json",
        "fmt_ckpt_path": local_dir / "acoustic_modeling" / "fm_emilia101k_singnet7k_repa",
        "vocoder_cfg_path": local_dir / "vocoder" / "config.json",
        "vocoder_ckpt_path": local_dir / "vocoder",
    }


def load_vevo2_pipeline(include_ar=True, local_dir=None, device=None):
    normalized_local_dir = None if local_dir is None else str(Path(local_dir))
    normalized_device = None if device is None else str(device)
    return _load_vevo2_pipeline_cached(include_ar, normalized_local_dir, normalized_device)


@lru_cache(maxsize=4)
def _load_vevo2_pipeline_cached(include_ar=True, local_dir=None, device=None):
    local_dir = download_vevo2_checkpoints(local_dir)
    device = get_device() if device is None else torch.device(device)
    paths = build_pipeline_paths(local_dir)
    pipeline_kwargs = {
        "content_style_tokenizer_ckpt_path": str(paths["content_style_tokenizer_ckpt_path"]),
        "fmt_cfg_path": str(paths["fmt_cfg_path"]),
        "fmt_ckpt_path": str(paths["fmt_ckpt_path"]),
        "vocoder_cfg_path": str(paths["vocoder_cfg_path"]),
        "vocoder_ckpt_path": str(paths["vocoder_ckpt_path"]),
        "device": device,
    }
    if include_ar:
        pipeline_kwargs.update(
            {
                "prosody_tokenizer_ckpt_path": str(paths["prosody_tokenizer_ckpt_path"]),
                "ar_cfg_path": str(paths["ar_cfg_path"]),
                "ar_ckpt_path": str(paths["ar_ckpt_path"]),
            }
        )
    return Vevo2InferencePipeline(**pipeline_kwargs)


def ensure_output_dir(output_dir=None):
    output_dir = DEFAULT_OUTPUT_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_fm_inference(
    pipeline,
    content_wav_path,
    reference_wav_path,
    output_path,
    shifted_src=True,
    flow_matching_steps=32,
):
    gen_audio = pipeline.inference_fm(
        src_wav_path=content_wav_path,
        timbre_ref_wav_path=reference_wav_path,
        use_pitch_shift=shifted_src,
        flow_matching_steps=flow_matching_steps,
    )
    return save_audio(gen_audio, output_path=str(output_path))


def run_fm_inference_chunked(
    pipeline,
    content_wav_path,
    reference_wav_path,
    output_path,
    shifted_src=True,
    flow_matching_steps=32,
    max_chunk_seconds=DEFAULT_MAX_FM_CHUNK_SECONDS,
):
    waveform, sample_rate = librosa.load(content_wav_path, sr=24000)
    max_chunk_samples = int(max_chunk_seconds * sample_rate)
    if max_chunk_samples <= 0:
        raise ValueError("max_chunk_seconds must be positive")

    if waveform.shape[0] <= max_chunk_samples:
        return run_fm_inference(
            pipeline,
            content_wav_path=content_wav_path,
            reference_wav_path=reference_wav_path,
            output_path=output_path,
            shifted_src=shifted_src,
            flow_matching_steps=flow_matching_steps,
        )

    generated_chunks = []
    with tempfile.TemporaryDirectory(prefix="vevo2-fm-chunks-") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        for index, start in enumerate(range(0, waveform.shape[0], max_chunk_samples)):
            chunk = waveform[start : start + max_chunk_samples]
            chunk_path = tmp_dir_path / f"chunk-{index:04d}.wav"
            wav_write(
                str(chunk_path),
                sample_rate,
                (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16),
            )
            gen_audio = pipeline.inference_fm(
                src_wav_path=str(chunk_path),
                timbre_ref_wav_path=reference_wav_path,
                use_pitch_shift=shifted_src,
                flow_matching_steps=flow_matching_steps,
            )
            generated_chunks.append(gen_audio)

    if not generated_chunks:
        raise RuntimeError("No audio chunks were generated")

    merged_audio = torch.cat(generated_chunks, dim=-1)
    return save_audio(merged_audio, output_path=str(output_path))


def run_tts_inference(
    pipeline,
    target_text,
    ref_wav_path,
    ref_text,
    output_path,
    timbre_ref_wav_path=None,
):
    if timbre_ref_wav_path is None:
        timbre_ref_wav_path = ref_wav_path
    gen_audio = pipeline.inference_ar_and_fm(
        target_text=target_text,
        style_ref_wav_path=ref_wav_path,
        style_ref_wav_text=ref_text,
        timbre_ref_wav_path=timbre_ref_wav_path,
        use_prosody_code=False,
    )
    return save_audio(gen_audio, output_path=str(output_path))


def run_editing_inference(
    pipeline,
    target_text,
    raw_wav_path,
    raw_text,
    output_path,
):
    gen_audio = pipeline.inference_ar_and_fm(
        target_text=target_text,
        prosody_wav_path=raw_wav_path,
        style_ref_wav_path=raw_wav_path,
        style_ref_wav_text=raw_text,
        timbre_ref_wav_path=raw_wav_path,
        use_prosody_code=True,
    )
    return save_audio(gen_audio, output_path=str(output_path))


def run_melody_control_inference(
    pipeline,
    target_text,
    style_ref_wav_path,
    style_ref_wav_text,
    melody_wav_path,
    output_path,
    timbre_ref_wav_path=None,
):
    if timbre_ref_wav_path is None:
        timbre_ref_wav_path = style_ref_wav_path

    gen_audio = pipeline.inference_ar_and_fm(
        target_text=target_text,
        prosody_wav_path=melody_wav_path,
        style_ref_wav_path=style_ref_wav_path,
        style_ref_wav_text=style_ref_wav_text,
        timbre_ref_wav_path=timbre_ref_wav_path,
        use_prosody_code=True,
    )
    return save_audio(gen_audio, output_path=str(output_path))


def get_default_phase1_smoke_inputs():
    return {
        "fm_content": REPO_ROOT / "samples" / "barry-white.wav",
        "fm_reference": REPO_ROOT / "samples" / "ian-mckellan.wav",
        "editing_audio": REPO_ROOT / "samples" / "ian-mckellan.wav",
        "editing_text": (
            "It is an ancient mariner, and he stoppeth one of three. "
            "By thy long grey beard and thy glittering eye, now wherefore stoppest me."
        ),
        "editing_target_text": (
            "It is an ancient mariner, and he stoppeth one of three. "
            "The wedding guest stood still and listened."
        ),
    }


def load_webui_pipelines():
    return {
        "fm": load_vevo2_pipeline(include_ar=False),
        "ar": load_vevo2_pipeline(include_ar=True),
    }
