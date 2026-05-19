import math
import os
import random
import re

import accelerate
import librosa
import numpy as np
import torch
import torchaudio
import torchvision
import whisper
from scipy.io.wavfile import write as wav_write
from IPython.display import Audio, display
from librosa.effects import pitch_shift
from librosa.feature import chroma_stft
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import is_flash_attn_2_available

from evaluation.metrics.f0.f0_corr import extract_f0_hz
from models.codec.amphion_codec.vocos import Vocos
from models.codec.coco.rep_coco_model import CocoContent, CocoContentStyle, CocoStyle
from models.codec.melvqgan.melspec import MelSpectrogram
from models.svc.flow_matching_transformer.fmt_model import FlowMatchingTransformer
from models.svc.vevo2.qwen_utils import gen_chat_prompt
from utils.util import load_config


supported_flash_attn = False
if not torch.cuda.is_available():
    print("No CUDA available")
    supported_flash_attn = False

if is_flash_attn_2_available():
    supported_flash_attn = True
    print("Flash Attention is supported")
else:
    print("Flash Attention is not supported")


def build_coco_model(coco_cfg, device, loading_decoder=False):
    coco_model_type = getattr(coco_cfg, "coco_type", "content_style")
    if coco_model_type == "content_style":
        model = CocoContentStyle(
            cfg=coco_cfg, construct_only_for_quantizer=not loading_decoder
        )
    elif coco_model_type == "content":
        model = CocoContent(
            cfg=coco_cfg, construct_only_for_quantizer=not loading_decoder
        )
    elif coco_model_type == "style":
        model = CocoStyle(
            cfg=coco_cfg, construct_only_for_quantizer=not loading_decoder
        )
    else:
        raise ValueError(f"Unknown coco type: {coco_model_type}")

    model.eval()
    model.to(device)
    return model


def build_fmt_model(cfg, device):
    model = FlowMatchingTransformer(cfg=cfg.model.flow_matching_transformer)
    model.eval()
    model.to(device)
    return model


def build_ar_model(ckpt_path, device):
    model_kwargs = {
        "device_map": device,
        "torch_dtype": "auto",
        "trust_remote_code": True,
    }
    if supported_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(ckpt_path, **model_kwargs)
    model.eval()
    return model


def build_mel_model(cfg, device):
    mel_model = MelSpectrogram(
        sampling_rate=cfg.preprocess.sample_rate,
        n_fft=cfg.preprocess.n_fft,
        num_mels=cfg.preprocess.num_mels,
        hop_size=cfg.preprocess.hop_size,
        win_size=cfg.preprocess.win_size,
        fmin=cfg.preprocess.fmin,
        fmax=cfg.preprocess.fmax,
    )
    mel_model.eval()
    mel_model.to(device)
    return mel_model


def build_vocoder_model(cfg, device):
    vocoder_model = Vocos(cfg=cfg.model.vocos)
    vocoder_model.eval()
    vocoder_model.to(device)
    return vocoder_model


def load_checkpoint(build_model_func, cfg, ckpt_path, device):
    model = build_model_func(cfg, device)
    accelerate.load_checkpoint_and_dispatch(model, ckpt_path)
    return model


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if total_params < 1e6:
        return f"{total_params} params"
    if total_params < 1e9:
        return f"{total_params / 1e6:.2f} M"
    return f"{total_params / 1e9:.2f} B"


def load_wav(wav_path, device, used_duration=None):
    if wav_path is None:
        speech = np.zeros((0))
        speech_tensor = torch.zeros(1, 0).to(device)
        speech16k = torch.zeros(1, 0).to(device)
    else:
        speech = librosa.load(wav_path, sr=24000)[0]
        if used_duration is not None:
            speech = speech[: int(used_duration * 24000)]
        speech_tensor = torch.tensor(speech).unsqueeze(0).to(device)
        speech16k = torchaudio.functional.resample(speech_tensor, 24000, 16000)
    return speech, speech_tensor, speech16k


def display_audio_in_notebook(wav, rate=24000):
    display(Audio(wav, rate=rate))


def save_audio(
    waveform, sr=24000, output_path=None, target_sample_rate=None, target_db=-25.0
):
    if target_sample_rate is not None and sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=target_sample_rate
        )
        waveform = resampler(waveform)
    else:
        target_sample_rate = sr

    rms = torch.sqrt(torch.mean(waveform**2))
    current_db = 20 * torch.log10(rms + 1e-9)
    gain = target_db - current_db
    normalized_waveform = waveform * (10 ** (gain / 20))

    try:
        torchaudio.save(output_path, normalized_waveform, target_sample_rate)
    except (ImportError, RuntimeError):
        waveform_np = normalized_waveform.detach().cpu().float().numpy()
        waveform_np = np.squeeze(waveform_np)
        waveform_np = np.clip(waveform_np, -1.0, 1.0)
        wav_write(output_path, target_sample_rate, (waveform_np * 32767).astype(np.int16))
    return output_path


def extract_special_ids(text, prefix="content_style"):
    if prefix == "content_style":
        pattern = r"<\|content_style_(\d+)\|>"
    elif prefix == "prosody":
        pattern = r"<\|prosody_(\d+)\|>"
    else:
        raise ValueError(f"Unknown prefix: {prefix}")

    return [int(item) for item in re.findall(pattern, text)]


class Vevo2InferencePipeline:
    def __init__(
        self,
        prosody_tokenizer_ckpt_path=None,
        content_style_tokenizer_ckpt_path=None,
        ar_cfg_path=None,
        ar_ckpt_path=None,
        fmt_cfg_path=None,
        fmt_ckpt_path=None,
        vocoder_cfg_path=None,
        vocoder_ckpt_path=None,
        device=None,
        use_vllm=False,
    ):
        self.device = device
        self.use_vllm = use_vllm
        self.prosody_tokenizer_ckpt_path = prosody_tokenizer_ckpt_path
        self.content_style_tokenizer_ckpt_path = content_style_tokenizer_ckpt_path

        if ar_cfg_path is not None and ar_ckpt_path is not None:
            self.ar_cfg = load_config(ar_cfg_path)
            assert not use_vllm, "VLLM is not supported yet"
            self.ar_model = build_ar_model(ar_ckpt_path, device)
            print(f"#Params of AR model: {count_parameters(self.ar_model)}")
            self.ar_tokenizer = AutoTokenizer.from_pretrained(
                ar_ckpt_path, local_files_only=True
            )
        else:
            self.ar_cfg = None
            self.ar_model = None

        if fmt_cfg_path is not None and fmt_ckpt_path is not None:
            self.fmt_cfg = load_config(fmt_cfg_path)
            self.fmt_model = load_checkpoint(
                build_fmt_model, self.fmt_cfg, fmt_ckpt_path, device
            )
            print(f"#Params of Flow Matching model: {count_parameters(self.fmt_model)}")
            if getattr(
                self.fmt_cfg.model.flow_matching_transformer,
                "use_text_as_condition",
                False,
            ):
                self.fmt_use_text_as_condition = True
                self.fmt_text_tokenizer = AutoTokenizer.from_pretrained(
                    self.fmt_cfg.preprocess.tokenizer_path
                )
            else:
                self.fmt_use_text_as_condition = False
            self.init_coco_tokenizer()

        if vocoder_cfg_path is not None and vocoder_ckpt_path is not None:
            self.vocoder_cfg = load_config(vocoder_cfg_path)
            self.mel_model = build_mel_model(self.vocoder_cfg, device)
            self.vocoder_model = load_checkpoint(
                build_vocoder_model, self.vocoder_cfg, vocoder_ckpt_path, device
            )
            print(f"#Params of Vocoder model: {count_parameters(self.vocoder_model)}")

    def init_coco_tokenizer(self):
        self.whisper_model = whisper.load_model("medium", self.device)
        self.whisper_model.eval()

        self.use_normed_whisper = getattr(
            self.fmt_cfg.model.coco, "use_normed_whisper", False
        )
        if self.use_normed_whisper:
            whisper_stats = torch.load(
                self.fmt_cfg.model.coco.whisper_stats_path,
                map_location=self.device,
            )
            self.whisper_mean = whisper_stats["mean"]
            self.whisper_std = whisper_stats["std"]

        if self.ar_model is not None:
            self.style_tokenizer = load_checkpoint(
                build_coco_model,
                self.ar_cfg.model.coco_style,
                self.prosody_tokenizer_ckpt_path,
                self.device,
            )
            print(
                f"#Params of CocoStyle model: {count_parameters(self.style_tokenizer)}"
            )

        self.content_style_tokenizer = load_checkpoint(
            build_coco_model,
            self.fmt_cfg.model.coco,
            self.content_style_tokenizer_ckpt_path,
            self.device,
        )
        print(
            f"#Params of CocoContentStyle model: {count_parameters(self.content_style_tokenizer)}"
        )

    @torch.no_grad()
    def extract_mel_feature(self, speech):
        mel_feature = self.mel_model(speech)
        mel_feature = mel_feature.transpose(1, 2)
        mel_feature = (mel_feature - self.vocoder_cfg.preprocess.mel_mean) / math.sqrt(
            self.vocoder_cfg.preprocess.mel_var
        )
        return mel_feature

    def spec_augment(self, mel, height):
        tgt = torchvision.transforms.functional.resize(mel, (height, mel.shape[-1]))
        if height >= mel.shape[-2]:
            return tgt[:, : mel.shape[-2], :]
        silence = tgt[:, -1:, :].repeat(1, mel.shape[-2] - height, 1)
        silence += torch.randn_like(silence) / 10
        return torch.cat((tgt, silence), 1)

    @torch.no_grad()
    def extract_whisper_features(self, wavs, frame_lens, spec_perturb=False):
        wavs = whisper.pad_or_trim(wavs)
        batch_mel = whisper.log_mel_spectrogram(wavs, device=self.device)
        if spec_perturb:
            height = random.randint(68, 92)
            batch_mel = self.spec_augment(batch_mel, height)

        features = self.whisper_model.embed_audio(batch_mel)
        max_len = int(frame_lens.max().item())
        mask = torch.arange(features.size(1), device=features.device).expand(
            len(frame_lens), -1
        ) < frame_lens.unsqueeze(1)
        features = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))

        if features.shape[1] >= max_len:
            features = features[:, :max_len, :]
        else:
            padding_frames = max_len - features.shape[1]
            last_frame = features[:, -1:, :]
            padding = last_frame.repeat(1, padding_frames, 1)
            features = torch.cat([features, padding], dim=1)

        if self.use_normed_whisper:
            features = (features - self.whisper_mean) / self.whisper_std
        return features

    @torch.no_grad()
    def extract_coco_codec(
        self,
        coco_codec_type,
        wav16k,
        wav24k_numpy,
        whisper_spec_perturb=False,
        frame_len_ratio=1.0,
        use_shifted_wav_to_extract_chromagram=False,
        use_shifted_wav_to_extract_whisper=False,
        pitch_shift_steps=0,
    ):
        frame_len = len(wav24k_numpy) // self.fmt_cfg.preprocess.hop_size

        if use_shifted_wav_to_extract_chromagram:
            chromagram_feats = self.get_chromagram(
                pitch_shift(wav24k_numpy, sr=24000, n_steps=pitch_shift_steps),
                frame_len,
            )
        else:
            chromagram_feats = self.get_chromagram(wav24k_numpy, frame_len)

        chromagram_feats = (
            torch.tensor(chromagram_feats, dtype=torch.float).unsqueeze(0).to(self.device)
        )

        if frame_len_ratio != 1.0:
            raw_len = chromagram_feats.shape[1]
            chromagram_feats = chromagram_feats.transpose(1, 2)
            chromagram_feats = torch.nn.functional.interpolate(
                chromagram_feats,
                size=int(raw_len * frame_len_ratio),
                mode="linear",
                align_corners=False,
            )
            chromagram_feats = chromagram_feats.transpose(1, 2)
            print(
                "Chromagram feats are sampled from "
                f"{raw_len} to {chromagram_feats.shape[1]}, ratio = {frame_len_ratio}"
            )

        if use_shifted_wav_to_extract_whisper:
            wav16k = pitch_shift(wav16k.cpu().numpy()[0], sr=16000, n_steps=pitch_shift_steps)
            wav16k = torch.tensor(wav16k).unsqueeze(0).to(self.device)

        if coco_codec_type in ["content_style", "content"]:
            whisper_feats = self.extract_whisper_features(
                wav16k,
                torch.tensor([frame_len], dtype=torch.long).to(self.device),
                spec_perturb=whisper_spec_perturb,
            )

        if coco_codec_type == "content_style":
            codecs, _ = self.content_style_tokenizer.quantize(
                whisper_feats.to(torch.float32), chromagram_feats.to(torch.float32)
            )
        elif coco_codec_type == "style":
            codecs, _ = self.style_tokenizer.quantize(chromagram_feats.to(torch.float32))
        else:
            raise ValueError(f"Unknown coco type: {coco_codec_type}")
        return codecs

    def get_chromagram(self, speech, speech_frames):
        chromagram = chroma_stft(
            y=speech,
            sr=self.fmt_cfg.preprocess.sample_rate,
            n_fft=self.fmt_cfg.preprocess.n_fft,
            hop_length=self.fmt_cfg.preprocess.hop_size,
            win_length=self.fmt_cfg.preprocess.win_size,
            n_chroma=24,
        ).T
        if chromagram.shape[0] < speech_frames:
            chromagram = np.pad(
                chromagram,
                (0, speech_frames - chromagram.shape[0]),
                mode="edge",
            )
        else:
            chromagram = chromagram[:speech_frames]
        return chromagram

    def get_shifted_steps(self, src_wav_path, timbre_ref_wav_path):
        if src_wav_path == timbre_ref_wav_path:
            return 0

        src_f0 = extract_f0_hz(src_wav_path)
        timbre_ref_f0 = extract_f0_hz(timbre_ref_wav_path)
        src_f0_median = np.median(src_f0)
        timbre_ref_f0_median = np.median(timbre_ref_f0)
        src_shifted_steps = 12 * np.log2(timbre_ref_f0_median / src_f0_median)
        src_shifted_steps = round(src_shifted_steps)

        if src_shifted_steps > 12:
            src_shifted_steps = src_shifted_steps % 12
        elif src_shifted_steps < -12:
            src_shifted_steps = src_shifted_steps % -12
        return src_shifted_steps

    @torch.no_grad()
    def inference_fm(
        self,
        src_wav_path,
        timbre_ref_wav_path,
        src_wav_text="",
        timbre_ref_wav_text="",
        whisper_spec_perturb=False,
        use_pitch_shift=False,
        used_duration_of_timbre_ref_wav_path=None,
        flow_matching_steps=32,
        display_audio=False,
    ):
        src_speech, _, src_speech16k = load_wav(src_wav_path, self.device)
        if display_audio:
            print("-" * 20)
            if src_wav_path == timbre_ref_wav_path:
                print("We want to reconstruct this audio:", src_wav_path)
                display_audio_in_notebook(src_wav_path, rate=24000)
            else:
                print("Source audio:")
                display_audio_in_notebook(src_speech, rate=24000)

        if use_pitch_shift:
            src_shifted_steps = self.get_shifted_steps(src_wav_path, timbre_ref_wav_path)
            if display_audio:
                print("-" * 20)
                print(f"src_shifted_steps: {src_shifted_steps}")
        else:
            src_shifted_steps = 0

        src_codecs = self.extract_coco_codec(
            "content_style",
            src_speech16k,
            src_speech,
            whisper_spec_perturb=whisper_spec_perturb,
            use_shifted_wav_to_extract_chromagram=use_pitch_shift,
            pitch_shift_steps=src_shifted_steps,
        )

        predict_mel_feat = self.code2mel(
            src_codecs,
            timbre_ref_wav_path,
            prefix_text=timbre_ref_wav_text + " " + src_wav_text,
            used_duration_of_timbre_ref_wav_path=used_duration_of_timbre_ref_wav_path,
            flow_matching_steps=flow_matching_steps,
            logging=display_audio,
        )
        return self.mel2audio(predict_mel_feat, logging=display_audio)

    def get_llm_prompt_text(self, text, follow_prosody_instruction, logging=False):
        del logging
        return gen_chat_prompt(
            text,
            add_assistant_token=True,
            follow_prosody_instruction=follow_prosody_instruction,
        )

    def get_llm_prompt_prosody(
        self,
        use_prosody_code,
        predict_target_prosody,
        prosody_wav_path=None,
        style_ref_wav_path=None,
        use_pitch_shift=False,
        prosody_wav_pitch_shift_steps=0,
        style_ref_wav_pitch_shift_steps=0,
        target_duration=None,
        logging=False,
    ):
        if not use_prosody_code:
            return ""

        if predict_target_prosody:
            raise NotImplementedError("Not implemented yet")

        assert prosody_wav_path is not None
        prosody_speech, _, prosody_speech16k = load_wav(prosody_wav_path, self.device)
        if target_duration is not None:
            prosody_wav_duration = prosody_speech.shape[0] / 24000
            prosody_ratio = target_duration / prosody_wav_duration
        else:
            prosody_ratio = 1.0

        prosody_wav_prosody_ids = self.extract_coco_codec(
            "style",
            prosody_speech16k,
            prosody_speech,
            frame_len_ratio=prosody_ratio,
            use_shifted_wav_to_extract_chromagram=use_pitch_shift,
            pitch_shift_steps=prosody_wav_pitch_shift_steps,
        )

        if style_ref_wav_path is not None:
            style_ref_speech, _, style_ref_speech16k = load_wav(
                style_ref_wav_path, self.device
            )
            style_ref_wav_prosody_ids = self.extract_coco_codec(
                "style",
                style_ref_speech16k,
                style_ref_speech,
                use_shifted_wav_to_extract_chromagram=use_pitch_shift,
                pitch_shift_steps=style_ref_wav_pitch_shift_steps,
            )
        else:
            style_ref_wav_prosody_ids = torch.zeros(1, 0).to(self.device)

        prosody_ids = torch.cat([style_ref_wav_prosody_ids, prosody_wav_prosody_ids], dim=1)
        prosody_text = "".join([f"<|prosody_{item}|>" for item in prosody_ids[0].tolist()])
        prosody_text = "<|prosody_start|>" + prosody_text + "<|prosody_end|>"

        if logging:
            print("-" * 20)
            print("Prosody (Melody) Audio: ", prosody_wav_path)
            display_audio_in_notebook(prosody_speech, rate=24000)
        return prosody_text

    def get_llm_prompt_contentstyle(
        self,
        style_ref_wav_path=None,
        use_pitch_shift=False,
        pitch_shift_steps=0,
        logging=False,
    ):
        if style_ref_wav_path is None:
            return "<|content_style_start|>"

        style_ref_speech, _, style_ref_speech16k = load_wav(style_ref_wav_path, self.device)
        if logging:
            print("-" * 20)
            print("Style Reference Audio: ", style_ref_wav_path)
            display_audio_in_notebook(style_ref_speech, rate=24000)

        prompt_output_ids = self.extract_coco_codec(
            "content_style",
            style_ref_speech16k,
            style_ref_speech,
            use_shifted_wav_to_extract_chromagram=use_pitch_shift,
            pitch_shift_steps=pitch_shift_steps,
        )
        prompt_output_text = "".join(
            [f"<|content_style_{item}|>" for item in prompt_output_ids[0].tolist()]
        )
        return "<|content_style_start|>" + prompt_output_text

    def parse_llm_generated_ids(self, generated_ids, llm_input_ids, logging=False):
        input_len = llm_input_ids.shape[1]
        generated_ids = generated_ids[:, input_len:]
        generated_text = self.ar_tokenizer.decode(
            generated_ids[0], skip_special_tokens=False
        )
        content_style_ids = extract_special_ids(generated_text, prefix="content_style")
        content_style_ids = (
            torch.tensor(content_style_ids, dtype=torch.long).to(self.device).unsqueeze(0)
        )
        if logging:
            print("-" * 20)
            print("LLM input_ids: ", llm_input_ids.shape)
            print("Generated content-style ids: ", content_style_ids.shape)
        return content_style_ids

    @torch.no_grad()
    def code2mel(
        self,
        contentstyle_codecs,
        timbre_ref_wav_path,
        prefix_text="",
        used_duration_of_timbre_ref_wav_path=None,
        flow_matching_steps=32,
        logging=False,
    ):
        timbre_ref_speech, timbre_ref_speech24k, timbre_ref_speech16k = load_wav(
            timbre_ref_wav_path,
            self.device,
            used_duration=used_duration_of_timbre_ref_wav_path,
        )
        if logging:
            print("-" * 20)
            print("Timbre Reference Audio: ", timbre_ref_wav_path)
            display_audio_in_notebook(timbre_ref_speech, rate=24000)

        timbre_ref_codecs = self.extract_coco_codec(
            "content_style", timbre_ref_speech16k, timbre_ref_speech
        )
        diffusion_input_codecs = torch.cat([timbre_ref_codecs, contentstyle_codecs], dim=1)
        diffusion_cond = self.fmt_model.cond_emb(diffusion_input_codecs)
        if self.fmt_model.do_resampling:
            diffusion_cond = self.fmt_model.resampling_layers(
                diffusion_cond.transpose(1, 2)
            ).transpose(1, 2)

        timbre_ref_mels = self.extract_mel_feature(timbre_ref_speech24k)
        if self.fmt_use_text_as_condition:
            prefix_text_ids = self.fmt_text_tokenizer.encode(
                prefix_text, add_special_tokens=False
            )
            prefix_text_ids = (
                torch.tensor(prefix_text_ids, dtype=torch.long)
                .to(self.device)
                .unsqueeze(0)
            )
            prefix_text_embedding = self.fmt_model.text_cond_emb(prefix_text_ids)
        else:
            prefix_text_embedding = None

        if prefix_text_embedding is not None:
            print("Vevo2 text conditioning is not supported by the local flow-matching transformer; ignoring prefix text embedding.")

        return self.fmt_model.reverse_diffusion(
            cond=diffusion_cond,
            prompt=timbre_ref_mels,
            n_timesteps=flow_matching_steps,
        )

    @torch.no_grad()
    def mel2audio(self, predict_mel_feat, logging=False):
        synthesized_audio = (
            self.vocoder_model(predict_mel_feat.transpose(1, 2)).detach().cpu()
        )[0]
        if logging:
            print("-" * 20)
            print("Synthesized Audio:")
            audio = synthesized_audio.numpy()[0]
            display_audio_in_notebook(audio, rate=24000)
        return synthesized_audio

    @torch.no_grad()
    def inference_ar_and_fm(
        self,
        target_text=None,
        prosody_wav_path=None,
        style_ref_wav_path=None,
        style_ref_wav_text="",
        timbre_ref_wav_path=None,
        use_prosody_code=True,
        predict_target_prosody=False,
        top_k=25,
        top_p=0.8,
        temperature=1.0,
        use_pitch_shift=False,
        prosody_wav_shifted_steps=0,
        style_ref_wav_shifted_steps=0,
        target_duration=None,
        used_duration_of_timbre_ref_wav_path=None,
        flow_matching_steps=32,
        display_audio=False,
    ):
        assert self.ar_model is not None
        assert target_text is not None
        assert timbre_ref_wav_path is not None

        if display_audio:
            print("-" * 20)
            print("Target text: \n", target_text)

        input_text = style_ref_wav_text + " " + target_text
        llm_prompt_text = self.get_llm_prompt_text(
            input_text, use_prosody_code, logging=display_audio
        )

        if use_pitch_shift:
            if prosody_wav_path is not None and prosody_wav_shifted_steps == 0:
                prosody_wav_shifted_steps = self.get_shifted_steps(
                    prosody_wav_path, timbre_ref_wav_path
                )
            if style_ref_wav_path is not None and style_ref_wav_shifted_steps == 0:
                style_ref_wav_shifted_steps = self.get_shifted_steps(
                    style_ref_wav_path, timbre_ref_wav_path
                )
            if display_audio:
                print("-" * 20)
                print(f"prosody_wav_shifted_steps: {prosody_wav_shifted_steps}")
                print(f"style_ref_wav_shifted_steps: {style_ref_wav_shifted_steps}")

        llm_prompt_prosody = self.get_llm_prompt_prosody(
            use_prosody_code,
            predict_target_prosody,
            prosody_wav_path=prosody_wav_path,
            style_ref_wav_path=style_ref_wav_path,
            use_pitch_shift=use_pitch_shift,
            prosody_wav_pitch_shift_steps=prosody_wav_shifted_steps,
            style_ref_wav_pitch_shift_steps=style_ref_wav_shifted_steps,
            target_duration=target_duration,
            logging=display_audio,
        )
        llm_prompt_contentstyle = self.get_llm_prompt_contentstyle(
            style_ref_wav_path,
            use_pitch_shift=use_pitch_shift,
            pitch_shift_steps=style_ref_wav_shifted_steps,
            logging=display_audio,
        )

        llm_prompt = llm_prompt_text + llm_prompt_prosody + llm_prompt_contentstyle
        llm_input_ids = self.ar_tokenizer.encode(llm_prompt, add_special_tokens=True)
        llm_input_ids = (
            torch.tensor(llm_input_ids, dtype=torch.long).to(self.device).unsqueeze(0)
        )

        if self.use_vllm:
            raise NotImplementedError("VLLM is not supported yet")

        generate_ids = self.ar_model.generate(
            input_ids=llm_input_ids,
            min_new_tokens=15,
            max_new_tokens=500,
            eos_token_id=self.ar_tokenizer.eos_token_id,
            do_sample=True,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
        )
        predicted_coco_codecs = self.parse_llm_generated_ids(
            generate_ids, llm_input_ids, logging=display_audio
        )

        predict_mel_feat = self.code2mel(
            predicted_coco_codecs,
            timbre_ref_wav_path,
            used_duration_of_timbre_ref_wav_path=used_duration_of_timbre_ref_wav_path,
            flow_matching_steps=flow_matching_steps,
            logging=display_audio,
        )
        return self.mel2audio(predict_mel_feat, logging=display_audio)

    @torch.no_grad()
    def inference_vocoder_resynthesis(self, wav_path, display_audio=False):
        _, speech24k, _ = load_wav(wav_path, self.device)
        mel = self.extract_mel_feature(speech24k)
        audio = self.vocoder_model(mel.transpose(1, 2)).detach().cpu()[0]
        if display_audio:
            print("Resynthesized audio:")
            display_audio_in_notebook(audio, rate=24000)
        return audio
