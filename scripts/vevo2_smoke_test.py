import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vevo2_backend import (
    ensure_output_dir,
    get_default_phase1_smoke_inputs,
    load_vevo2_pipeline,
    run_editing_inference,
    run_fm_inference,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1 Vevo2 backend smoke test")
    parser.add_argument(
        "mode",
        choices=["fm", "editing"],
        help="Which Vevo2 path to smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        default="./output/vevo2-smoke",
        help="Directory for generated smoke-test outputs.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=16,
        help="Flow matching steps to use for the smoke test.",
    )
    parser.add_argument(
        "--content",
        help="Override content/source audio path for FM mode.",
    )
    parser.add_argument(
        "--reference",
        help="Override timbre/style reference audio path for FM mode.",
    )
    parser.add_argument(
        "--audio",
        help="Override raw audio path for editing mode.",
    )
    parser.add_argument(
        "--raw-text",
        help="Override raw transcript for editing mode.",
    )
    parser.add_argument(
        "--target-text",
        help="Override target text for editing mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    defaults = get_default_phase1_smoke_inputs()
    output_dir = ensure_output_dir(args.output_dir)

    include_ar = args.mode == "editing"
    pipeline = load_vevo2_pipeline(include_ar=include_ar)

    if args.mode == "fm":
        content = Path(args.content) if args.content else defaults["fm_content"]
        reference = Path(args.reference) if args.reference else defaults["fm_reference"]
        output_path = output_dir / "fm-smoke.wav"
        result = run_fm_inference(
            pipeline,
            content_wav_path=str(content),
            reference_wav_path=str(reference),
            output_path=output_path,
            flow_matching_steps=args.steps,
        )
    else:
        audio = Path(args.audio) if args.audio else defaults["editing_audio"]
        raw_text = args.raw_text if args.raw_text else defaults["editing_text"]
        target_text = (
            args.target_text if args.target_text else defaults["editing_target_text"]
        )
        output_path = output_dir / "editing-smoke.wav"
        result = run_editing_inference(
            pipeline,
            target_text=target_text,
            raw_wav_path=str(audio),
            raw_text=raw_text,
            output_path=output_path,
        )

    print(result)


if __name__ == "__main__":
    main()
