# Vevo 2 WebUI Implementation Plan

## Goal

Integrate Vevo 2 into this repository and replace the current desktop Tkinter application with a browser-based WebUI.

## Scope Decisions

- Replace the current Tkinter desktop flows instead of extending them.
- Keep the existing vendored Amphion tree and import the smallest Vevo 2 upstream surface needed.
- Use a WebUI that can handle audio upload, playback, long-running inference, and task-specific forms.
- Stage the work so backend integration lands before the full UI migration.

## Current State

- [x] Scoped the existing launcher and GUI entry points.
- [x] Confirmed Vevo 2 is not present in the vendored Amphion snapshot.
- [x] Confirmed most shared Vevo 2 dependencies already exist locally.
- [x] Confirmed this repo currently uses desktop Tkinter, not a web UI.
- [x] Identified that [app.py](./app.py) currently has inverted version aliases for Vevo 1 and Vevo 1.5.

## Deliverables

- [ ] Vevo 2 backend integration wired to `RMSnow/Vevo2`.
- [x] Browser-based WebUI for Vevo 2 tasks.
- [x] Launcher updated to start the WebUI instead of Tkinter.
- [ ] Documentation updated for install, launch, model download behavior, and task usage.
- [ ] Smoke-tested inference for core Vevo 2 task paths.

## Phase 1: Backend Integration

### Objective

Import and validate the missing Vevo 2 inference stack without changing the UI yet.

### Tasks

- [x] Vendor the upstream `Amphion/models/svc/vevo2` package into this repo.
- [x] Review imported files for compatibility with the current vendored Amphion snapshot.
- [x] Add any missing Vevo 2 runtime dependencies to [requirements.txt](./requirements.txt).
- [x] Create a thin local adapter for checkpoint loading and repo-specific path handling.
- [x] Add a backend smoke test script for Vevo 2 FM inference.
- [x] Add a backend smoke test script for Vevo 2 AR+FM inference.

### Acceptance Criteria

- [x] `RMSnow/Vevo2` checkpoints download and load successfully.
- [x] FM-only inference produces an output waveform.
- [x] AR+FM inference produces an output waveform.
- [x] No wider Amphion rebase is required beyond the necessary Vevo 2 files.

## Phase 2: WebUI Foundation

### Objective

Introduce the browser-based UI that will replace the current Tkinter application.

### Tasks

- [x] Choose and standardize on the WebUI framework.
- [x] Create a new WebUI entry point.
- [x] Add shared UI helpers for audio upload, preview, and output playback.
- [x] Add output directory and run-state handling.
- [x] Add progress and error reporting suitable for long inference runs.
- [x] Define how the WebUI will be launched from [app.py](./app.py).

### Acceptance Criteria

- [x] The app launches in a browser-accessible UI.
- [x] Users can upload inputs, trigger inference, and retrieve generated output.
- [x] Errors are surfaced in the UI without crashing the app.

## Phase 3: Vevo 2 Task Surfaces

### Objective

Expose Vevo 2 as task-specific workflows instead of one overloaded form.

### Tasks

- [x] Add FM VC/SVC workflow.
- [x] Add TTS / text-to-singing workflow.
- [x] Add editing workflow.
- [x] Add singing style conversion workflow.
- [x] Add support for long files (slice target into chunks of up to 15s, then reconstruct appending to make a file with the same length and tempo as the original file for FM-based workflows).
- [x] Add melody control workflow.
- [x] Reuse only the useful helper UX from Vevo 1.5, such as auto-transcription and audio truncation warnings.

### Acceptance Criteria

- [x] Each task has the minimum required inputs and clear labels.
- [x] Generated output can be previewed and saved.
- [x] Task-specific validation prevents invalid input combinations.

## Phase 4: Migration Away From Tkinter

### Objective

Replace the current desktop entry points with the WebUI path.

### Tasks

- [x] Update [app.py](./app.py) to launch the WebUI.
- [x] Fix the existing version alias mix-up in [app.py](./app.py).
- [x] Remove [vevo_gui.py](./vevo_gui.py) and [vevosing_gui.py](./vevosing_gui.py) as legacy tools.
- [x] Remove Tkinter-only assumptions from project documentation.
- [x] Verify the top-level run path matches the new browser workflow.

### Acceptance Criteria

- [x] The default launch path starts the WebUI.
- [x] Tkinter is no longer the primary interface.
- [x] Documentation no longer describes the app as a desktop GUI.

## Phase 5: Validation and Documentation

### Objective

Lock down the integration with basic runtime checks and updated docs.

### Tasks

- [x] Smoke test FM inference end to end.
- [x] Smoke test TTS inference end to end.
- [x] Smoke test editing inference end to end.
- [x] Document system dependencies such as PyTorch and `espeak-ng` if still required.
- [x] Document model download size and likely VRAM expectations.
- [ ] Update screenshots for all WebUI workflows.

### Acceptance Criteria

- [x] README matches the implemented workflow.
- [x] New users can install dependencies and launch the WebUI using documented steps.
- [x] Core Vevo 2 flows are manually verified.

## Risks and Open Questions

- [ ] Confirm whether the current vendored Amphion snapshot is fully compatible with upstream Vevo 2 files.
- [ ] Confirm the final WebUI framework choice before UI implementation starts.
- [ ] Confirm whether Whisper-based auto-transcription remains optional or becomes a recommended default for AR tasks.
- [ ] Confirm whether legacy Vevo 1 and Vevo 1.5 modes stay exposed in the new UI or are split from Vevo 2.
- [ ] Confirm target hardware assumptions for acceptable Vevo 2 inference performance.

## Immediate Next Steps

1. Run Phase 5 end-to-end smoke tests for FM, TTS, and Editing.
2. Finalize README with dependency, model size, and hardware guidance.
3. Add updated screenshots and usage examples for all WebUI workflows.
