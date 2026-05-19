from pathlib import Path
from functools import lru_cache

import gradio as gr
import librosa
import whisper

from vevo2_backend import (
    DEFAULT_MAX_FM_CHUNK_SECONDS,
    ensure_output_dir,
    get_default_phase1_smoke_inputs,
    load_vevo2_pipeline,
    run_editing_inference,
    run_fm_inference,
    run_fm_inference_chunked,
    run_melody_control_inference,
    run_tts_inference,
)


DEFAULTS = get_default_phase1_smoke_inputs()
OUTPUT_DIR = ensure_output_dir("./output/webui")
MAX_FM_DIRECT_SECONDS = DEFAULT_MAX_FM_CHUNK_SECONDS


SHADCN_CSS = """
:root {
    --background: #0b1220;
    --foreground: #e2e8f0;
    --muted-foreground: #94a3b8;
    --card: #111a2e;
    --card-foreground: #e2e8f0;
    --primary: #22d3ee;
    --primary-foreground: #001018;
    --accent: #1e293b;
    --border: #2a3b57;
    --ring: #22d3ee;
    --radius: 14px;
}

body,
.gradio-container {
    font-family: "Avenir Next", Avenir, "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif !important;
    color: var(--foreground) !important;
    background:
        radial-gradient(1100px 420px at -10% -15%, rgba(34, 211, 238, 0.14) 0%, rgba(34, 211, 238, 0) 66%),
        radial-gradient(900px 420px at 110% -18%, rgba(59, 130, 246, 0.18) 0%, rgba(59, 130, 246, 0) 68%),
        linear-gradient(180deg, #090f1b 0%, #0b1220 100%) !important;
}

.app-shell {
    max-width: 1240px;
    margin: 0 auto;
    padding: 22px 14px 44px;
}

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid #2b415f;
    border-radius: calc(var(--radius) + 8px);
    background: linear-gradient(145deg, #0f1c33 0%, #142847 58%, #17365f 100%);
    box-shadow: 0 18px 32px -20px rgba(0, 0, 0, 0.68);
    padding: 24px;
    margin-bottom: 16px;
}

.hero::before {
    content: "";
    position: absolute;
    inset: -1px;
    background: linear-gradient(130deg, rgba(34, 211, 238, 0.28), rgba(34, 211, 238, 0) 36%, rgba(59, 130, 246, 0.25) 75%, rgba(59, 130, 246, 0));
    pointer-events: none;
}

.hero > * {
    position: relative;
    z-index: 1;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #9ae6f8;
    background: rgba(7, 18, 34, 0.65);
    border: 1px solid rgba(154, 230, 248, 0.32);
    border-radius: 999px;
    padding: 6px 11px;
}

.hero-title {
    margin: 14px 0 8px;
    font-size: clamp(32px, 4.5vw, 50px);
    line-height: 1.02;
    letter-spacing: -0.03em;
    font-weight: 800;
    color: #f8fbff;
    text-shadow: 0 2px 16px rgba(2, 10, 22, 0.65);
}

.hero-subtitle {
    margin: 0;
    max-width: 860px;
    color: #b5c5d8;
    font-size: 15px;
}

.tabs-wrap {
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius);
    background: var(--background-fill-secondary);
    backdrop-filter: blur(12px);
    box-shadow: 0 15px 30px -25px rgba(0, 0, 0, 0.25);
}

.tabs-wrap .tab-nav {
    gap: 8px;
    padding: 10px;
    border-bottom: 1px solid var(--border-color-primary);
    background: var(--background-fill-primary);
}

.tabs-wrap .tab-nav button {
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    background: transparent !important;
    color: var(--body-text-color) !important;
    font-weight: 700 !important;
}

.tabs-wrap [role="tab"] {
    color: var(--body-text-color) !important;
    font-weight: 700 !important;
}

.tabs-wrap .tab-nav button.selected {
    border-color: var(--border-color-primary) !important;
    background: var(--color-accent-soft) !important;
    color: var(--color-accent) !important;
    box-shadow: 0 4px 12px -9px rgba(0, 0, 0, 0.18);
}

.tabs-wrap [role="tab"][aria-selected="true"] {
    color: var(--color-accent) !important;
}

.workflow-card {
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius);
    background: var(--background-fill-primary);
    box-shadow: 0 18px 30px -28px rgba(0, 0, 0, 0.2);
    padding: 14px;
}

.workflow-card h3 {
    margin: 4px 0 10px;
    font-size: 22px;
    letter-spacing: -0.01em;
    color: var(--color-accent);
}

.workflow-help {
    color: var(--body-text-color-subdued);
    font-size: 13px;
    margin-bottom: 10px;
}

.compact-btn button,
.run-btn button {
    border-radius: 10px !important;
}

.run-btn button {
    border: 1px solid #22d3ee !important;
    background: #22d3ee !important;
    color: #001018 !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.run-btn button:hover {
    transform: translateY(-1px);
    box-shadow: 0 9px 16px -10px rgba(34, 211, 238, 0.55);
}

.footer-note {
    margin-top: 12px;
    color: var(--body-text-color-subdued);
    font-size: 13px;
}

body.dark .app-shell .tabs-wrap.tabs,
body.dark .app-shell .tabs-wrap.tabs .tab-wrapper {
    background: rgba(11, 20, 35, 0.9) !important;
    border-color: #2a3b57 !important;
    box-shadow: 0 15px 30px -25px rgba(0, 0, 0, 0.6);
}

body.dark .tabs-wrap .tab-nav,
body.dark .tabs-wrap .tab-wrapper {
    background: rgba(10, 18, 32, 0.95) !important;
    border-bottom-color: #2a3b57 !important;
}

body.dark .tabs-wrap [role="tab"] {
    color: #e2e8f0 !important;
}

body.dark .tabs-wrap [role="tab"][aria-selected="true"] {
    color: #7ee8fb !important;
}

body.dark .workflow-card {
    background: #111a2e !important;
    border-color: #2a3b57 !important;
    box-shadow: 0 18px 30px -28px rgba(0, 0, 0, 0.72);
}

body.dark .workflow-card h3 {
    color: #97ecfb;
}

body.dark .workflow-help,
body.dark .footer-note {
    color: #94a3b8;
}

body.light,
.light .gradio-container {
    --background: #eef3fb;
    --foreground: #0f172a;
    --muted-foreground: #475569;
    --card: #ffffff;
    --card-foreground: #0f172a;
    --border: #c9d6ea;
    color: var(--foreground) !important;
    background:
        radial-gradient(1100px 420px at -10% -15%, rgba(14, 116, 144, 0.09) 0%, rgba(14, 116, 144, 0) 66%),
        radial-gradient(900px 420px at 110% -18%, rgba(37, 99, 235, 0.1) 0%, rgba(37, 99, 235, 0) 68%),
        linear-gradient(180deg, #f7fbff 0%, #eef3fb 100%) !important;
}

body.light .hero,
.light .hero {
    border-color: #9fc2ea;
    background: linear-gradient(145deg, #dff1ff 0%, #cde5ff 60%, #d8ecff 100%);
    box-shadow: 0 18px 32px -20px rgba(51, 65, 85, 0.35);
}

body.light .hero::before,
.light .hero::before {
    background: linear-gradient(130deg, rgba(14, 116, 144, 0.18), rgba(14, 116, 144, 0) 36%, rgba(37, 99, 235, 0.16) 75%, rgba(37, 99, 235, 0));
}

body.light .hero-badge,
.light .hero-badge {
    color: #0b4f71;
    background: rgba(255, 255, 255, 0.74);
    border-color: rgba(11, 79, 113, 0.28);
}

body.light .hero-title,
.light .hero-title {
    color: #0b1220;
    text-shadow: none;
}

body.light .hero-subtitle,
.light .hero-subtitle {
    color: #334155;
}

body.light .tabs-wrap,
.light .tabs-wrap {
    background: rgba(255, 255, 255, 0.9);
    border-color: #c9d6ea;
    box-shadow: 0 15px 30px -25px rgba(15, 23, 42, 0.28);
}

body.light .tabs-wrap .tab-nav,
.light .tabs-wrap .tab-nav {
    background: rgba(248, 251, 255, 0.96);
    border-bottom-color: #c9d6ea;
}

body.light .tabs-wrap .tab-nav button,
.light .tabs-wrap .tab-nav button,
body.light .tabs-wrap [role="tab"],
.light .tabs-wrap [role="tab"] {
    color: #334155 !important;
}

body.light .tabs-wrap .tab-nav button.selected,
.light .tabs-wrap .tab-nav button.selected,
body.light .tabs-wrap [role="tab"][aria-selected="true"],
.light .tabs-wrap [role="tab"][aria-selected="true"] {
    color: #0b4f71 !important;
    background: #e7f2ff !important;
    border-color: #8fb6e6 !important;
    box-shadow: 0 4px 12px -9px rgba(14, 116, 144, 0.32);
}

body.light .workflow-card,
.light .workflow-card {
    background: #ffffff;
    border-color: #c9d6ea;
    box-shadow: 0 18px 30px -28px rgba(51, 65, 85, 0.28);
}

body.light .workflow-card h3,
.light .workflow-card h3 {
    color: #0b4f71;
}

body.light .workflow-help,
.light .workflow-help,
body.light .footer-note,
.light .footer-note {
    color: #475569;
}
"""


def _resolve_path(path_value):
    if path_value is None:
        return None
    if isinstance(path_value, tuple):
        path_value = path_value[0]
    return str(Path(path_value))


@lru_cache(maxsize=1)
def _get_whisper_model():
    return whisper.load_model("base")


def _audio_duration(path_value):
    if not path_value:
        return None
    return float(librosa.get_duration(path=path_value))


def _duration_warning(path_value):
    duration = _audio_duration(path_value)
    if duration is None:
        return ""
    if duration > MAX_FM_DIRECT_SECONDS:
        return (
            f"Input duration: {duration:.2f}s. This exceeds {MAX_FM_DIRECT_SECONDS:.0f}s; "
            "enable long-file chunking to preserve full length and tempo."
        )
    return f"Input duration: {duration:.2f}s."


def transcribe_audio(audio_path):
    resolved = _resolve_path(audio_path)
    if not resolved:
        raise gr.Error("Provide an audio file to transcribe.")
    model = _get_whisper_model()
    result = model.transcribe(resolved, fp16=False)
    text = result.get("text", "").strip()
    if not text:
        raise gr.Error("Transcription returned empty text.")
    return text


def infer_fm(content_audio, reference_audio, steps, use_long_file_chunking):
    pipeline = load_vevo2_pipeline(include_ar=False)
    content_path = _resolve_path(content_audio)
    reference_path = _resolve_path(reference_audio)
    if not content_path or not reference_path:
        raise gr.Error("Provide both a source audio and a timbre reference audio.")

    output_path = OUTPUT_DIR / "fm-output.wav"
    if use_long_file_chunking:
        saved_path = run_fm_inference_chunked(
            pipeline,
            content_wav_path=content_path,
            reference_wav_path=reference_path,
            output_path=output_path,
            flow_matching_steps=steps,
            max_chunk_seconds=MAX_FM_DIRECT_SECONDS,
        )
    else:
        saved_path = run_fm_inference(
            pipeline,
            content_wav_path=content_path,
            reference_wav_path=reference_path,
            output_path=output_path,
            flow_matching_steps=steps,
        )
    return str(saved_path)


def infer_tts(target_text, style_audio, style_text, timbre_audio):
    pipeline = load_vevo2_pipeline(include_ar=True)
    style_path = _resolve_path(style_audio)
    timbre_path = _resolve_path(timbre_audio) if timbre_audio else None
    if not target_text.strip():
        raise gr.Error("Target text is required.")
    if not style_path:
        raise gr.Error("Provide a style reference audio.")

    output_path = OUTPUT_DIR / "tts-output.wav"
    saved_path = run_tts_inference(
        pipeline,
        target_text=target_text,
        ref_wav_path=style_path,
        ref_text=style_text,
        timbre_ref_wav_path=timbre_path,
        output_path=output_path,
    )
    return str(saved_path)


def infer_editing(target_text, raw_audio, raw_text):
    pipeline = load_vevo2_pipeline(include_ar=True)
    raw_path = _resolve_path(raw_audio)
    if not target_text.strip():
        raise gr.Error("Target text is required.")
    if not raw_path:
        raise gr.Error("Provide a raw audio reference.")

    output_path = OUTPUT_DIR / "editing-output.wav"
    saved_path = run_editing_inference(
        pipeline,
        target_text=target_text,
        raw_wav_path=raw_path,
        raw_text=raw_text,
        output_path=output_path,
    )
    return str(saved_path)


def infer_style_conversion(source_audio, style_audio, steps, use_long_file_chunking):
    return infer_fm(source_audio, style_audio, steps, use_long_file_chunking)


def infer_melody_control(target_text, style_audio, style_text, melody_audio, timbre_audio):
    pipeline = load_vevo2_pipeline(include_ar=True)
    style_path = _resolve_path(style_audio)
    melody_path = _resolve_path(melody_audio)
    timbre_path = _resolve_path(timbre_audio) if timbre_audio else None

    if not target_text.strip():
        raise gr.Error("Target text is required.")
    if not style_path:
        raise gr.Error("Provide a style reference audio.")
    if not melody_path:
        raise gr.Error("Provide a melody/prosody guide audio.")

    output_path = OUTPUT_DIR / "melody-control-output.wav"
    saved_path = run_melody_control_inference(
        pipeline,
        target_text=target_text,
        style_ref_wav_path=style_path,
        style_ref_wav_text=style_text,
        melody_wav_path=melody_path,
        timbre_ref_wav_path=timbre_path,
        output_path=output_path,
    )
    return str(saved_path)


def build_webui():
    with gr.Blocks(title="Vevo 2 WebUI", css=SHADCN_CSS) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <section class=\"hero\">
                  <span class=\"hero-badge\">Vevo 2 Studio</span>
                  <h1 class=\"hero-title\">Voice and Singing Workbench</h1>
                  <p class=\"hero-subtitle\">Shadcn-inspired controls with task-focused workflows for FM, TTS, editing, style transfer, and melody-guided generation.</p>
                </section>
                """
            )

            with gr.Tabs(elem_classes=["tabs-wrap"]):
                with gr.Tab("FM"):
                    with gr.Group(elem_classes=["workflow-card"]):
                        gr.Markdown("### FM Voice Conversion")
                        gr.Markdown(
                            "Drop a source clip and a timbre reference, then render a converted output.",
                            elem_classes=["workflow-help"],
                        )
                        with gr.Row():
                            content_audio = gr.Audio(
                                label="Source audio",
                                type="filepath",
                                value=str(DEFAULTS["fm_content"]),
                            )
                            reference_audio = gr.Audio(
                                label="Timbre reference",
                                type="filepath",
                                value=str(DEFAULTS["fm_reference"]),
                            )
                        fm_duration_hint = gr.Markdown()
                        content_audio.change(
                            fn=_duration_warning,
                            inputs=[content_audio],
                            outputs=[fm_duration_hint],
                        )
                        use_long_file_chunking = gr.Checkbox(
                            label=f"Enable long-file chunking (> {MAX_FM_DIRECT_SECONDS:.0f}s)",
                            value=True,
                        )
                        steps = gr.Slider(
                            4, 64, value=16, step=1, label="Flow matching steps"
                        )
                        fm_output = gr.Audio(label="Generated output", type="filepath")
                        fm_button = gr.Button("Run FM", elem_classes=["run-btn"])
                        fm_button.click(
                            infer_fm,
                            inputs=[
                                content_audio,
                                reference_audio,
                                steps,
                                use_long_file_chunking,
                            ],
                            outputs=[fm_output],
                        )

                with gr.Tab("TTS"):
                    with gr.Group(elem_classes=["workflow-card"]):
                        gr.Markdown("### TTS / Text-to-Singing")
                        gr.Markdown(
                            "Generate spoken or sung output from text with style and optional timbre guidance.",
                            elem_classes=["workflow-help"],
                        )
                        target_text = gr.Textbox(
                            label="Target text",
                            value="I just want someone to talk to.",
                            lines=4,
                        )
                        with gr.Row():
                            style_audio = gr.Audio(
                                label="Style reference audio",
                                type="filepath",
                                value=str(DEFAULTS["fm_reference"]),
                            )
                            timbre_audio = gr.Audio(
                                label="Optional timbre reference audio",
                                type="filepath",
                            )
                        style_text = gr.Textbox(
                            label="Style reference transcript",
                            value="It is an ancient mariner, and he stoppeth one of three.",
                            lines=3,
                        )
                        transcribe_style_text_button = gr.Button(
                            "Auto-transcribe style audio",
                            elem_classes=["compact-btn"],
                        )
                        transcribe_style_text_button.click(
                            transcribe_audio,
                            inputs=[style_audio],
                            outputs=[style_text],
                        )
                        tts_output = gr.Audio(label="Generated output", type="filepath")
                        tts_button = gr.Button("Run TTS", elem_classes=["run-btn"])
                        tts_button.click(
                            infer_tts,
                            inputs=[target_text, style_audio, style_text, timbre_audio],
                            outputs=[tts_output],
                        )

                with gr.Tab("Editing"):
                    with gr.Group(elem_classes=["workflow-card"]):
                        gr.Markdown("### Speech / Singing Editing")
                        gr.Markdown(
                            "Rewrite content while preserving speaker identity from the raw clip.",
                            elem_classes=["workflow-help"],
                        )
                        editing_text = gr.Textbox(
                            label="Target text",
                            value=DEFAULTS["editing_target_text"],
                            lines=4,
                        )
                        raw_audio = gr.Audio(
                            label="Raw audio",
                            type="filepath",
                            value=str(DEFAULTS["editing_audio"]),
                        )
                        raw_text = gr.Textbox(
                            label="Raw transcript",
                            value=DEFAULTS["editing_text"],
                            lines=3,
                        )
                        transcribe_raw_text_button = gr.Button(
                            "Auto-transcribe raw audio",
                            elem_classes=["compact-btn"],
                        )
                        transcribe_raw_text_button.click(
                            transcribe_audio,
                            inputs=[raw_audio],
                            outputs=[raw_text],
                        )
                        editing_output = gr.Audio(
                            label="Generated output", type="filepath"
                        )
                        editing_button = gr.Button(
                            "Run Editing", elem_classes=["run-btn"]
                        )
                        editing_button.click(
                            infer_editing,
                            inputs=[editing_text, raw_audio, raw_text],
                            outputs=[editing_output],
                        )

                with gr.Tab("Singing Style Conversion"):
                    with gr.Group(elem_classes=["workflow-card"]):
                        gr.Markdown("### Singing Style Conversion")
                        gr.Markdown(
                            "Transform the singing style while preserving source melody and timing.",
                            elem_classes=["workflow-help"],
                        )
                        with gr.Row():
                            style_conv_source = gr.Audio(
                                label="Source singing",
                                type="filepath",
                                value=str(DEFAULTS["fm_content"]),
                            )
                            style_conv_target = gr.Audio(
                                label="Target style/timbre reference",
                                type="filepath",
                                value=str(DEFAULTS["fm_reference"]),
                            )
                        style_conv_duration_hint = gr.Markdown()
                        style_conv_source.change(
                            fn=_duration_warning,
                            inputs=[style_conv_source],
                            outputs=[style_conv_duration_hint],
                        )
                        style_conv_chunking = gr.Checkbox(
                            label=f"Enable long-file chunking (> {MAX_FM_DIRECT_SECONDS:.0f}s)",
                            value=True,
                        )
                        style_conv_steps = gr.Slider(
                            4, 64, value=16, step=1, label="Flow matching steps"
                        )
                        style_conv_output = gr.Audio(
                            label="Generated output", type="filepath"
                        )
                        style_conv_button = gr.Button(
                            "Run Singing Style Conversion",
                            elem_classes=["run-btn"],
                        )
                        style_conv_button.click(
                            infer_style_conversion,
                            inputs=[
                                style_conv_source,
                                style_conv_target,
                                style_conv_steps,
                                style_conv_chunking,
                            ],
                            outputs=[style_conv_output],
                        )

                with gr.Tab("Melody Control"):
                    with gr.Group(elem_classes=["workflow-card"]):
                        gr.Markdown("### Melody Control")
                        gr.Markdown(
                            "Generate target text while following external melody/prosody guidance.",
                            elem_classes=["workflow-help"],
                        )
                        melody_text = gr.Textbox(
                            label="Target text",
                            value="I just want someone to talk to.",
                            lines=4,
                        )
                        with gr.Row():
                            melody_style_audio = gr.Audio(
                                label="Style reference audio",
                                type="filepath",
                                value=str(DEFAULTS["fm_reference"]),
                            )
                            melody_guide_audio = gr.Audio(
                                label="Melody/prosody guide audio",
                                type="filepath",
                                value=str(DEFAULTS["editing_audio"]),
                            )
                        melody_style_text = gr.Textbox(
                            label="Style reference transcript",
                            value=DEFAULTS["editing_text"],
                            lines=3,
                        )
                        melody_timbre_audio = gr.Audio(
                            label="Optional timbre reference audio",
                            type="filepath",
                        )
                        transcribe_melody_style_button = gr.Button(
                            "Auto-transcribe style audio",
                            elem_classes=["compact-btn"],
                        )
                        transcribe_melody_style_button.click(
                            transcribe_audio,
                            inputs=[melody_style_audio],
                            outputs=[melody_style_text],
                        )
                        melody_output = gr.Audio(
                            label="Generated output", type="filepath"
                        )
                        melody_button = gr.Button(
                            "Run Melody Control", elem_classes=["run-btn"]
                        )
                        melody_button.click(
                            infer_melody_control,
                            inputs=[
                                melody_text,
                                melody_style_audio,
                                melody_style_text,
                                melody_guide_audio,
                                melody_timbre_audio,
                            ],
                            outputs=[melody_output],
                        )

            gr.Markdown(
                f"Outputs are written to {OUTPUT_DIR}.",
                elem_classes=["footer-note"],
            )

    return demo


def launch_webui(server_name="127.0.0.1", server_port=7860, share=False):
    demo = build_webui()
    demo.launch(server_name=server_name, server_port=server_port, share=share)
