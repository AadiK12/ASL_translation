# Phase 1 Handoff - Environment Proof

This file is a self-contained instruction packet for an implementation agent. It describes exactly what Phase 1 should build, what it must not build, and how to decide whether Phase 1 is complete.

Repository root:

```text
/Users/aadikhanna/Github/Edvise-Technologies/ASL_translation
```

Read first:

- `PROJECT_CONTRACT.md`
- `README.md`

## 1. Phase 1 Goal

Phase 1 is the environment proof for the V-JEPA 2 video encoder path.

The only question Phase 1 must answer is:

```text
Can this environment take one video clip, decode it, preprocess it, run frozen V-JEPA 2, and return a usable embedding tensor?
```

The output of Phase 1 is not a trained model. It is a verified smoke test proving that the core video encoder can run.

## 2. Phase 1 Architecture

```text
local or remote sample video
-> video decoder
-> deterministic 64-frame sampler
-> V-JEPA 2 video processor
-> frozen facebook/vjepa2-vitl-fpc64-256 encoder
-> last_hidden_state embedding tensor
-> smoke-test JSON artifact
```

Expected feature shape for the starting checkpoint is approximately:

```text
[1, 8192, 1024]
```

Interpretation:

```text
1 video clip
8192 spatiotemporal visual tokens
1024-dimensional feature vector per token
```

The exact shape must be read from the actual model output and saved in the smoke-test artifact. Do not hard-fail only because the sequence length differs; log the actual shape and flag whether it matched expectation.

## 3. Scope Boundaries

### Build in Phase 1

- Python project setup.
- Minimal package structure needed for video/encoder smoke testing.
- A script that runs one video through V-JEPA 2.
- Device detection for local Mac and possible CUDA environments.
- Robust error reporting.
- A saved local metrics/artifact JSON.
- README setup instructions for Phase 1.

### Do Not Build in Phase 1

- No ASL Citizen ingestion.
- No WLASL ingestion.
- No train/validation/test split.
- No classifier head.
- No top-1/top-5 accuracy.
- No attentive probe.
- No temporal encoder.
- No visual-to-LLM connector.
- No LLM decoder.
- No SFT or RL post-training.
- No Label Studio workflow.
- No cloud job runner unless local V-JEPA 2 cannot run at all and the user explicitly asks for a cloud fallback.

The north-star continuous translation architecture is documented in `PROJECT_CONTRACT.md`, but Phase 1 only proves the visual encoder path.

## 4. Required Deliverables

Create or update:

```text
pyproject.toml
scripts/smoke_test_vjepa2.py
src/asl_translation/__init__.py
src/asl_translation/video/
src/asl_translation/encoders/
artifacts/smoke_tests/.gitkeep
README.md
```

Optional if useful:

```text
src/asl_translation/video/sampling.py
src/asl_translation/encoders/vjepa2.py
src/asl_translation/utils/env.py
```

Do not commit or push unless the user explicitly asks.

## 5. Dependency Guidance

Use Python 3.10+.

Prefer a simple, reproducible local setup. `uv` is acceptable if available; otherwise use `python -m venv .venv` plus `pip`.

Core dependencies:

```text
torch
transformers
accelerate
torchcodec
numpy
```

Optional development dependencies:

```text
pytest
ruff
```

Implementation agent must verify current install instructions against official docs before finalizing exact dependency pins.

Official references:

- Hugging Face V-JEPA2 docs: https://huggingface.co/docs/transformers/en/model_doc/vjepa2
- V-JEPA2 ViT-L model card: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256
- Meta V-JEPA2 repository: https://github.com/facebookresearch/vjepa2

As of the current reference docs, the Hugging Face usage pattern is:

```python
import numpy as np
from torchcodec.decoders import VideoDecoder
from transformers import AutoModel, AutoVideoProcessor

processor = AutoVideoProcessor.from_pretrained("facebook/vjepa2-vitl-fpc64-256")
model = AutoModel.from_pretrained(
    "facebook/vjepa2-vitl-fpc64-256",
    device_map="auto",
    attn_implementation="sdpa",
)

vr = VideoDecoder(video_path_or_url)
frame_idx = np.arange(0, 64)
video = vr.get_frames_at(indices=frame_idx).data
inputs = processor(video, return_tensors="pt").to(model.device)
outputs = model(**inputs)
encoder_outputs = outputs.last_hidden_state
```

The Phase 1 script should follow this pattern but add better device handling, frame sampling, timing, artifact writing, and error reporting.

## 6. Device Strategy

Local-first target:

```text
Mac development environment first
```

Device priority:

```text
cuda if available
mps if available
cpu fallback
```

Recommended behavior:

- Print detected backend.
- Print PyTorch version.
- Print whether CUDA is available.
- Print whether MPS is available.
- Use `model.eval()`.
- Use `torch.no_grad()`.
- Do not train anything.
- Do not require gradients.

Suggested dtype behavior:

```text
cuda: try float16 or bfloat16 if supported
mps: start conservative; use float32 unless float16 is verified
cpu: use float32
```

If dtype/backend errors occur, retry once with a safer dtype and record both attempts in the artifact.

## 7. Smoke Test Script Requirements

Main script:

```text
scripts/smoke_test_vjepa2.py
```

Minimum CLI:

```bash
python scripts/smoke_test_vjepa2.py --video path/to/sample.mp4
```

Recommended CLI options:

```text
--video PATH_OR_URL
--model facebook/vjepa2-vitl-fpc64-256
--frames 64
--device auto|cuda|mps|cpu
--dtype auto|float32|float16|bfloat16
--output-dir artifacts/smoke_tests
--save-features false
```

Script responsibilities:

1. Parse CLI args.
2. Resolve device.
3. Resolve dtype.
4. Load video using `torchcodec.decoders.VideoDecoder`.
5. Sample exactly 64 frame indices.
6. Load `AutoVideoProcessor`.
7. Load `AutoModel`.
8. Move inputs/model to the selected device where appropriate.
9. Run encoder inference with gradients disabled.
10. Read `outputs.last_hidden_state`.
11. Print a concise success summary.
12. Save a JSON artifact.
13. Exit nonzero on true failure.

## 8. Frame Sampling Requirements

The script should handle at least:

- clips with exactly 64+ frames;
- clips longer than 64 frames;
- clips shorter than 64 frames, if `torchcodec` allows repeated or nearest-neighbor indices;
- decoder failures with clear error messages.

Preferred sampling:

```text
uniformly sample 64 indices across the full clip when frame count is available
```

Fallback sampling:

```text
np.arange(0, 64)
```

Do not implement complex ASL-specific sampling in Phase 1. That belongs in later preprocessing phases.

## 9. Smoke Test Artifact

Write one JSON artifact per run:

```text
artifacts/smoke_tests/<timestamp>_vjepa2_smoke.json
```

Required fields:

```json
{
  "phase": "phase_1_environment_proof",
  "success": true,
  "timestamp": "ISO-8601 timestamp",
  "model": "facebook/vjepa2-vitl-fpc64-256",
  "video": "path or url",
  "device": "mps/cuda/cpu",
  "dtype": "float32/float16/bfloat16",
  "frames_requested": 64,
  "output_shape": [1, 8192, 1024],
  "expected_shape": [1, 8192, 1024],
  "shape_matches_expectation": true,
  "elapsed_seconds_total": 0.0,
  "elapsed_seconds_model_load": 0.0,
  "elapsed_seconds_decode": 0.0,
  "elapsed_seconds_inference": 0.0,
  "torch_version": "",
  "transformers_version": "",
  "torchcodec_available": true,
  "cuda_available": false,
  "mps_available": true,
  "error": null
}
```

On failure, still write an artifact when possible:

```json
{
  "phase": "phase_1_environment_proof",
  "success": false,
  "error": "clear error message",
  "failure_stage": "model_load/decode/preprocess/inference"
}
```

Do not save full feature tensors by default. If `--save-features true` is provided, save a small `.pt` file under `artifacts/smoke_tests/` and make sure large generated feature files remain ignored by git.

## 10. Expected Console Output

The command should print a human-readable summary:

```text
Phase 1 V-JEPA2 smoke test
Model: facebook/vjepa2-vitl-fpc64-256
Video: path/to/sample.mp4
Device: mps
DType: float32
Frames: 64
Output shape: [1, 8192, 1024]
Inference seconds: 12.4
Artifact: artifacts/smoke_tests/2026-..._vjepa2_smoke.json
SUCCESS
```

## 11. Acceptance Criteria

Phase 1 is complete only when:

- `scripts/smoke_test_vjepa2.py` exists.
- The environment setup is documented.
- One video can be passed through V-JEPA 2.
- `outputs.last_hidden_state` or equivalent encoder features are produced.
- A smoke-test JSON artifact is saved.
- The artifact records device, dtype, output shape, timing, package versions, and success/failure.
- README explains how to run the smoke test.
- The implementation does not start Phase 2 work.

Hard success condition:

```text
one real video clip -> V-JEPA2 embedding tensor
```

## 12. Phase 1 Decision Output

At the end of Phase 1, report one of:

```text
Outcome A: Local works well.
Continue local-first through dataset and feature-cache development.

Outcome B: Local works but is slow.
Keep local development, but plan cloud CUDA for full feature extraction.

Outcome C: Local encoder path fails.
Keep repo/data/split work local, but run encoder jobs on Linux CUDA.
```

The report should include the measured time for one clip and any backend limitations discovered.

## 13. Common Failure Modes

Handle and document:

- missing or incompatible `torchcodec`;
- video decoder cannot read the file;
- clip has too few frames;
- model download/auth/network failure;
- `device_map="auto"` selects an unexpected device;
- MPS backend unsupported operation;
- dtype mismatch;
- out-of-memory error;
- output object does not contain `last_hidden_state`.

Do not hide errors. Record the failure stage and the full exception string in the artifact.

## 14. Validation Checklist

Before calling Phase 1 complete:

- Run the smoke test once.
- Inspect the JSON artifact.
- Confirm no large model/data artifacts were accidentally staged.
- Confirm no dataset/training code was added.
- Confirm README instructions match the actual command.
- Confirm the final response states whether local Mac execution is viable.

## 15. Handoff Summary for the Implementing Agent

Build the smallest reliable V-JEPA 2 encoder smoke test.

Keep the project local-first.

Do not train a model.

Do not ingest datasets.

Do not implement the temporal encoder, visual-to-LLM connector, or LLM decoder yet.

Produce one command that proves the video encoder works and one JSON artifact that records what happened.
