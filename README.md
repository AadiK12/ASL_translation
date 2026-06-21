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

Phase 0 is the project contract. It defines the scope, architecture, tools, phase gates, deliverables, and success metrics before implementation starts.

Read the contract first:

- [PROJECT_CONTRACT.md](PROJECT_CONTRACT.md)
- [PHASE_1_ENVIRONMENT_PROOF.md](PHASE_1_ENVIRONMENT_PROOF.md)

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
