# ASL Translation

Local-first learning project for isolated American Sign Language sign recognition with V-JEPA 2.

The v0 goal is a signer-independent isolated-sign classifier:

```text
short ASL sign video
-> frozen V-JEPA 2 video encoder
-> trained probe/classifier
-> top-k gloss predictions
```

This is not a continuous ASL-to-English translator. The project starts with a fixed vocabulary, signer-independent evaluation, cached video embeddings, and a human-review workflow that can be activated later.

The north-star architecture is documented in the project contract: continuous video, signer crop, frozen V-JEPA 2 sliding-window features, temporal encoder, visual-to-LLM connector, and LLM decoder. That path is post-v0 and should not block the isolated-sign recognizer.

## Current Status

Phase 0 (project contract) is accepted. Phase 1 (environment proof) is implemented:
a smoke test that runs one video clip through the frozen V-JEPA 2 encoder and
records the result.

Read the contract first:

- [PROJECT_CONTRACT.md](PROJECT_CONTRACT.md)
- [PHASE_1_ENVIRONMENT_PROOF.md](PHASE_1_ENVIRONMENT_PROOF.md)

## Phase 1: V-JEPA 2 Environment Proof

Phase 1 answers one question: can this environment decode a clip, preprocess it,
run frozen `facebook/vjepa2-vitl-fpc64-256`, and return an embedding tensor? It
trains nothing — it produces one embedding and one JSON artifact.

### Setup

Requires Python 3.10+.

```bash
# Using uv (preferred if available)
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or with stdlib venv + pip
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> Note: `torchcodec` requires FFmpeg to be available on your system. On macOS:
> `brew install ffmpeg`. Verify the install instructions in the
> [V-JEPA 2 HF docs](https://huggingface.co/docs/transformers/en/model_doc/vjepa2)
> if a dependency fails to import.

### Run the smoke test

```bash
# Uses a hosted sample clip by default (downloads the model on first run)
python scripts/smoke_test_vjepa2.py

# Or point it at your own clip
python scripts/smoke_test_vjepa2.py --video path/to/sample.mp4
```

Useful options:

```text
--model         facebook/vjepa2-vitl-fpc64-256
--frames        64
--device        auto | cuda | mps | cpu
--dtype         auto | float32 | float16 | bfloat16
--output-dir    artifacts/smoke_tests
--save-features true | false
```

On success it prints the output shape (expected `[1, 8192, 1024]`), the inference
time, and writes `artifacts/smoke_tests/<timestamp>_vjepa2_smoke.json`. On
failure it still writes an artifact recording the failure stage and error.

Device priority is `cuda → mps → cpu`. The encoder runs in eval mode under
`torch.no_grad()`; MPS defaults to `float32`, and a failed half-precision run
retries once on a safer dtype (both attempts are recorded in the artifact).

## Initial Direction

- Dataset path: ASL Citizen subset first; WLASL100 as secondary benchmark.
- Compute path: local Mac first, cloud CUDA only when V-JEPA 2 feature extraction requires it.
- Tracking path: local metrics by default, optional W&B later.
- Model path: frozen V-JEPA 2 encoder, mean-pool baseline, attentive probe, then supervised/post-training experiments.
- Demo path: CLI inference first, Streamlit upload demo later.
- North-star path: temporal encoder, visual-to-LLM connector, and frozen/LoRA LLM decoder after v0 is measurable.

## Non-Goals for v0

- continuous ASL translation
- real-time Zoom or Meet translation
- speech synthesis
- commercial productization
- full encoder fine-tuning as the first approach
