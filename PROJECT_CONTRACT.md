# ASL Sign Recognition with V-JEPA 2 - Project Contract

Status: Phase 0 accepted  
Accepted date: 2026-06-19  
Repository: `ASL_translation`  
Primary objective: build a rigorous signer-independent isolated-sign recognizer while learning how modern video encoders represent motion.

## 1. What We Are Building

We are building a research-style machine learning system that takes a short video clip containing one isolated American Sign Language sign and predicts the corresponding gloss label from a fixed vocabulary.

The first version is not a fluent ASL translator. It is an isolated-sign classifier designed to answer a narrower technical question:

> Given a short clip of a single sign, can a frozen V-JEPA 2 video encoder plus a small trained probe recognize the sign when the signer was never seen during training?

The core output of the project is not only a trained classifier. The project should also produce a clean experimental pipeline, signer-independent evaluation, confusion analysis, and a human-in-the-loop data improvement process.

## 2. Project Scope

### In Scope for v0

- Isolated ASL sign recognition.
- Fixed vocabulary, starting around 100 signs.
- Signer-independent train, validation, and test splits.
- Frozen V-JEPA 2 video encoder.
- Mean-pool linear probe baseline.
- Attentive probe classifier.
- Cached video embeddings for fast probe training.
- Top-1 and top-5 accuracy.
- Confusion analysis and failure review.
- Human-in-the-loop label verification and targeted data collection.
- Educational post-training experiments after the supervised baseline works.
- A local inference demo after the training pipeline works.

### Out of Scope for v0

- Continuous ASL-to-English translation.
- Full ASL grammar interpretation.
- Real-time Zoom, Meet, or webcam translation.
- Speech synthesis.
- Commercial productization.
- Full fine-tuning of the video encoder as the default approach.
- RLHF-style training as the primary path before a supervised baseline exists.

### Stretch Scope

- Vocabulary expansion beyond the first 100 signs.
- WLASL100, PopSign, or MS-ASL as additional datasets.
- Signer crop preprocessing.
- LoRA or partial unfreezing on top V-JEPA 2 blocks.
- Pairwise preference or reward-based post-training experiments.
- Short phrase recognition with sequence modeling.
- Sliding-window live inference.

## 3. Guiding Principles

1. Signer-independent evaluation is mandatory. No signer can appear in more than one split.
2. The vocabulary and split must be locked before serious model training.
3. The encoder starts frozen. We train probes first.
4. Cached embeddings are the default training substrate.
5. Accuracy numbers must be accompanied by confusion and failure analysis.
6. Human-in-the-loop starts as active learning and label correction.
7. SFT/RL-style post-training is an educational later track, not the first modeling shortcut.
8. The project must be honest about ASL: isolated gloss recognition is not fluent ASL translation.
9. Dataset licensing matters. Restricted datasets must stay separate from commercial product work.

## 4. Technical Architecture

### End-to-End v0 Pipeline

```text
raw isolated-sign video clips
-> canonical dataset manifest
-> signer-independent split
-> frame sampling and preprocessing
-> frozen V-JEPA 2 video encoder
-> cached patch-token embeddings
-> trained probe/classifier
-> signer-independent evaluation
-> confusion-driven annotation queue
-> improved dataset and retrained probe
```

### Model Architecture

```text
Video clip
  -> sample 64 RGB frames
  -> resize/normalize to 256 x 256
  -> frozen V-JEPA 2 encoder
  -> patch-token sequence embeddings
  -> trainable probe
  -> linear classifier
  -> gloss logits
  -> top-k predicted signs
```

### Starting Encoder

- Model: `facebook/vjepa2-vitl-fpc64-256`
- Backbone: V-JEPA 2 ViT-L
- Input frames: 64 frames per clip
- Input resolution: 256 x 256
- Encoder status: frozen for v0
- Expected hidden dimension: 1024
- Expected token count: 8192 tokens per clip

Approximate token structure:

```text
64 frames / 2-frame tubelets = 32 temporal steps
256 / 16 = 16 spatial patches wide
256 / 16 = 16 spatial patches high
32 * 16 * 16 = 8192 tokens
```

### Probe Ladder

The project will climb this ladder in order:

1. Mean-pool linear probe.
2. Attentive probe.
3. Supervised fine-tuning of the probe on verified/cleaned examples.
4. Optional LoRA or partial unfreeze only if the attentive probe plateaus and the failure analysis suggests encoder adaptation is needed.
5. Optional preference/reward-based post-training experiments after the supervised system is measurable.
6. Full fine-tuning only as a later research experiment, not as a default path.

## 5. Tools and Stack

### Core ML Stack

- Python 3.10+
- PyTorch
- Local Mac development for as much of the pipeline as possible
- CUDA-enabled GPU environment for full encoder feature extraction if local runs are too slow
- Hugging Face `transformers`
- `torchcodec` for video decoding
- Hugging Face `datasets`
- NumPy
- scikit-learn
- local JSONL/CSV metrics by default
- optional Weights & Biases experiment tracking

### Data and Annotation

- Initial dataset: ASL Citizen subset, starting with a local-feasible fixed vocabulary.
- Secondary benchmark: WLASL100, if we want comparability with older standard benchmark work.
- Alternate datasets: PopSign ASL, MS-ASL.
- Annotation/review: Label Studio when we need a real review interface; simple CSV review exports before that.
- Candidate annotation tools:
  - Label Studio
  - CVAT
  - simple CSV/manual review workflow
  - lightweight custom web app later

### Development and Experiment Tools

- Git for version control.
- Markdown project docs.
- YAML or TOML config files for experiments.
- Local scripts for reproducible data, feature, training, and evaluation steps.
- Optional notebooks for exploration only; production logic should live in scripts/modules.

### Local-First Compute Strategy

The project should run on the local Mac for as long as practical:

- repo development;
- dataset metadata parsing;
- manifest generation;
- signer-independent split validation;
- preprocessing logic tests;
- small smoke tests;
- local metrics and report generation;
- probe training from cached features if the feature subset is small enough.

The likely first non-local requirement is full V-JEPA 2 feature extraction. If local CPU/MPS inference is too slow or unsupported for the full dataset, the pipeline should support running only the encoder-cache job on a rented Linux CUDA GPU, then copying cached embeddings back for local analysis and probe experiments.

## 6. Expected Repository Structure

```text
ASL_translation/
  PROJECT_CONTRACT.md
  README.md
  pyproject.toml
  configs/
    dataset/
    model/
    train/
  data/
    raw/
    manifests/
    splits/
    processed/
  features/
  artifacts/
    reports/
    figures/
    checkpoints/
  notebooks/
  scripts/
  src/
    asl_translation/
      data/
      video/
      encoders/
      probes/
      training/
      evaluation/
      annotation/
```

## 7. Phase Plan

Each phase has a concrete outcome and a gate. We do not move to the next phase until the gate passes.

### Phase 0 - Project Contract

Purpose: define what we are building, what we are not building, the architecture, the tooling, the evaluation standard, and the phased deliverables.

What happens:

- Create this contract.
- Confirm scope and non-goals.
- Decide first dataset.
- Decide first compute environment.
- Decide initial annotation workflow.
- Define success metrics and phase gates.

Deliverables:

- `PROJECT_CONTRACT.md`
- initial `README.md`
- initial repo structure

Success gate:

- The project goal, scope, architecture, tools, and phase deliverables are explicit enough that implementation can begin without re-litigating the project direction.

Current decisions:

- First dataset path: ASL Citizen subset for clean, consent-based, isolated-sign data.
- Secondary benchmark path: WLASL100 if we want standard benchmark comparability.
- Compute path: local-first hybrid. Use the Mac for everything possible; use cloud CUDA only when the encoder requires it.
- Annotation path: simple CSV review exports first; Label Studio when the review workflow needs a real UI.
- Experiment tracking path: local metrics first, W&B optional through config.
- End product: learning project first, with a working demo, GitHub-quality implementation, and lightweight research-style report as outputs.
- ASL Citizen subset rule: choose a balanced 100-sign subset using usable clip count and signer coverage, not just the most frequent labels.
- v0 performance target: 60% top-1 and 85% top-5 on held-out signers for the first 100-sign subset, revisited after subset inspection.
- Demo path: CLI inference first, Streamlit upload demo later.
- Timeline: phase-gated rather than date-gated.

Deferred decisions:

- first rented GPU provider if local encoding is too slow;
- whether to turn on W&B before or after the first baseline;
- final public writeup shape once results exist.

### Phase 1 - Environment Proof

Purpose: prove the V-JEPA 2 encoder can run in the chosen environment.

Architecture at this phase:

```text
one video file
-> video decoder
-> AutoVideoProcessor
-> frozen V-JEPA 2 encoder
-> embedding tensor
```

What happens:

- Create Python environment.
- Install PyTorch, `transformers`, `torchcodec`, and core dependencies.
- Load `facebook/vjepa2-vitl-fpc64-256`.
- Run one clip through the encoder.
- Print and save the embedding shape.

Deliverables:

- `scripts/smoke_test_vjepa2.py`
- environment setup docs
- smoke-test output artifact

Success gate:

- One clip produces a V-JEPA 2 feature tensor without training anything.

### Phase 2 - Dataset Manifest

Purpose: convert public dataset metadata into a canonical manifest the rest of the pipeline can trust.

Architecture at this phase:

```text
dataset source
-> metadata loader
-> canonical manifest
-> quality summary
```

What happens:

- Load ASL Citizen metadata first.
- Select the first fixed vocabulary.
- Normalize labels.
- Resolve video paths or URLs.
- Extract or validate signer IDs.
- Mark failed, unavailable, or unusable clips.

Manifest columns:

```text
clip_id
gloss
signer_id
video_path_or_url
source_dataset
duration_seconds
frame_count
status
notes
```

Deliverables:

- `data/manifests/<dataset>_manifest.csv`
- dataset summary report
- unusable clip log

Success gate:

- We can report clips per gloss, clips per signer, signers per gloss, and total usable clips.

### Phase 3 - Signer-Independent Split

Purpose: create the evaluation foundation.

Architecture at this phase:

```text
canonical manifest
-> signer-level split algorithm
-> train split
-> validation split
-> test split
-> leakage verification report
```

What happens:

- Split by signer ID, not by clip.
- Keep class distribution as balanced as possible.
- Save train, validation, and test manifests.
- Run automated leakage checks.

Deliverables:

- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`
- `artifacts/reports/split_report.md`

Success gate:

- Zero signer overlap across train, validation, and test.
- Each split has enough class coverage to support evaluation.

### Phase 4 - Video Preprocessing

Purpose: standardize raw videos into model-ready frame tensors.

Architecture at this phase:

```text
raw video
-> decode frames
-> sample 64 frames
-> resize and normalize
-> model-ready tensor
```

What happens:

- Implement deterministic frame sampling.
- Handle short clips, long clips, and decode failures.
- Use the V-JEPA 2 video processor for resize and normalization.
- Log failures with reason codes.

Deliverables:

- preprocessing module
- preprocessing validation report
- decode failure report

Success gate:

- A high percentage of usable clips can be converted into model-ready tensors reproducibly.

### Phase 5 - Frozen Feature Cache

Purpose: run the expensive encoder once and train probes from cached embeddings.

Architecture at this phase:

```text
model-ready tensor
-> frozen V-JEPA 2 encoder
-> patch-token embeddings
-> feature file
```

What happens:

- Run all train, validation, and test clips through V-JEPA 2.
- Save embeddings in fp16 unless precision testing says otherwise.
- Store feature metadata linking every tensor to clip ID, gloss, and signer ID.

Deliverables:

- `features/<dataset>/<split>/`
- feature index file
- cache validation report

Success gate:

- Probe training can run without decoding video or invoking V-JEPA 2.

### Phase 6 - Mean-Pool Baseline

Purpose: establish the simplest defensible baseline.

Architecture at this phase:

```text
cached token embeddings
-> mean pooling
-> linear classifier
-> gloss logits
```

What happens:

- Train a linear classifier on mean-pooled features.
- Track top-1 and top-5 accuracy.
- Save checkpoints and metrics.

Deliverables:

- baseline training script
- trained baseline checkpoint
- W&B run or local metrics file
- baseline evaluation report

Success gate:

- We have reproducible signer-independent train, validation, and test metrics.

### Phase 7 - Attentive Probe

Purpose: build the real v0 classifier.

Architecture at this phase:

```text
cached token embeddings
-> learnable query attention
-> pooled representation
-> linear classifier
-> gloss logits
```

What happens:

- Implement attentive probe.
- Train with cross-entropy.
- Compare directly against the mean-pool baseline.

Deliverables:

- attentive probe module
- training config
- trained attentive probe checkpoint
- comparison report against baseline

Success gate:

- Attentive probe improves validation and/or test performance on held-out signers.

### Phase 8 - Evaluation and Diagnostics

Purpose: understand model behavior, not just headline accuracy.

Architecture at this phase:

```text
trained model
-> predictions
-> metrics
-> confusion matrix
-> failure buckets
-> candidate annotation set
```

What happens:

- Compute top-1 and top-5 accuracy.
- Compute per-class accuracy.
- Compute signer-level performance.
- Generate confusion matrix.
- Identify highest-value failure examples.
- Separate likely model failures from likely label/data failures.

Deliverables:

- evaluation report
- confusion matrix figure
- per-class accuracy table
- failure review CSV

Success gate:

- We have a ranked set of failure modes and a concrete annotation queue.

### Phase 9 - Supervised Fine-Tuning Track

Purpose: implement the first post-baseline training improvement in the supervised setting.

Architecture at this phase:

```text
supervised examples
-> cached token embeddings
-> attentive probe
-> supervised update
-> improved classifier
```

What happens:

- Treat the baseline attentive probe as the starting model.
- Fine-tune the probe with cross-entropy on the supervised training data.
- Add verified/corrected examples from review when they become available.
- Optionally rebalance classes or upweight newly verified difficult examples.

Deliverables:

- supervised fine-tuning config
- fine-tuned probe checkpoint
- before/after evaluation report

Success gate:

- Supervised fine-tuning improves held-out signer validation or test performance, or gives a clear diagnostic reason why it does not.

### Phase 10 - Ablations

Purpose: test which architecture and preprocessing choices actually matter.

Experiment candidates:

- 16 frames vs 64 frames.
- different frame sampling strategies.
- full-frame vs signer crop.
- mean-pool vs attentive probe.
- frozen encoder vs LoRA, only if justified.
- V-JEPA 2 ViT-L vs larger checkpoint, only if compute allows.

Deliverables:

- ablation configs
- ablation results table
- recommendation for the default v0 model

Success gate:

- We can explain which changes improve signer-independent accuracy and which do not.

### Phase 11 - Human-In-The-Loop Annotation

Purpose: use model failures to improve data quality and coverage.

Architecture at this phase:

```text
model predictions
-> low-confidence/confused examples
-> human review queue
-> verified labels or new clips
-> updated manifest
-> re-cache features
-> retrain probe
-> accuracy delta report
```

What happens:

- Export review tasks for confused or low-confidence examples.
- Define the schema for human corrections, preferences, and new clip submissions.
- Use Label Studio once the workflow needs a real UI.
- Ask signer collaborators to verify labels or add new examples when collaborators exist.
- Update manifest with verified labels when verification data exists.
- Re-run feature caching for changed/new clips.
- Retrain and compare against previous round.

Deliverables:

- annotation task export
- correction/preference schema
- verified label import
- updated manifest
- round-over-round accuracy report

Success gate:

- v0 gate: we can generate a concrete review queue and import schema from model failures.
- activation gate: when signer collaborators exist, we can measure accuracy change per annotation round.

### Phase 12 - Preference and Reward-Based Post-Training

Purpose: implement SFT/RL-style ideas in a way that makes sense for a closed-vocabulary classifier.

Important framing:

For isolated sign recognition, corrected labels plus cross-entropy are usually the strongest and cleanest training signal. RLHF in the language-model sense is not the natural primary method. We can still implement post-training ideas for learning purposes after the supervised pipeline is rigorous.

Architecture at this phase:

```text
model top-k predictions
-> human correction or ranking
-> preference/reward dataset
-> ranking, DPO-style, or reward-weighted objective
-> updated probe/classifier
```

Candidate experiments:

- pairwise ranking loss over preferred gloss vs rejected gloss;
- DPO-style objective over top-k class logits;
- reward-weighted supervised learning using human feedback scores;
- contextual-bandit active-learning policy for selecting which clips humans should review.

Deliverables:

- preference data schema
- post-training experiment config
- updated checkpoint
- comparison report against ordinary supervised fine-tuning

Success gate:

- Post-training must be compared against the simpler supervised correction baseline. It is useful if it improves held-out signer metrics or teaches us something measurable about feedback objectives.

### Phase 13 - Optional Encoder Adaptation

Purpose: test whether the frozen encoder is the bottleneck.

Architecture at this phase:

```text
video tensor
-> V-JEPA 2 with small trainable adaptation
-> attentive probe
-> classifier
```

What happens:

- Try LoRA or partial unfreezing on upper blocks.
- Compare against frozen attentive probe.
- Monitor overfitting closely.

Deliverables:

- adaptation training config
- adapted checkpoint
- comparison report

Success gate:

- Encoder adaptation must improve held-out signer performance, not just training accuracy.

### Phase 14 - Demo Layer

Purpose: make the trained system inspectable by a human.

Architecture at this phase:

```text
uploaded isolated-sign clip
-> preprocessing
-> V-JEPA 2 feature extraction
-> trained probe
-> top-k gloss predictions
```

What happens:

- Build a local upload-based demo.
- Show top-5 predictions and confidence.
- Show that the model is limited to the fixed vocabulary.

Deliverables:

- local demo app
- inference script
- demo documentation

Success gate:

- A user can upload a short isolated-sign clip and receive top-k predictions.

## 8. Metrics

Primary metrics:

- signer-independent top-1 accuracy
- signer-independent top-5 accuracy

Secondary metrics:

- per-class accuracy
- signer-level accuracy
- confusion matrix
- calibration or confidence quality
- accuracy gain per annotation round
- post-training gain over supervised fine-tuning baseline

Metrics that are not acceptable as primary claims:

- held-out clips from seen signers
- training accuracy
- cherry-picked demo performance
- performance on a tiny manual sample without signer split validation

### v0 Success Thresholds

Two levels of success are useful:

1. Rigorous success: the pipeline works end to end with verified signer-independent splits, reproducible metrics, and interpretable diagnostics.
2. Performance success: the attentive probe beats the mean-pool baseline and reaches a pre-declared accuracy target on the held-out signer test set.

Performance target for the first ASL Citizen 100-sign subset:

- top-1 accuracy: 60%
- top-5 accuracy: 85%

These targets should be revisited after we inspect the exact subset, class balance, signer coverage, and baseline difficulty.

## 9. Risks and Mitigations

### Risk: Signer Leakage

If signers appear in multiple splits, reported performance is inflated.

Mitigation:

- Split only by signer ID.
- Add automated leakage tests.
- Include signer counts in every split report.

### Risk: Dataset Label Noise

Public ASL datasets can contain inconsistent or noisy gloss labels.

Mitigation:

- Track source labels.
- Review confused examples.
- Use signer verification for high-impact examples.

### Risk: Compute Constraints

V-JEPA 2 video encoding is expensive.

Mitigation:

- Start with frozen encoder.
- Cache embeddings once.
- Train probes from cached features.
- Use fp16 features by default.

### Risk: Scope Creep Toward Translation

Continuous ASL translation is a different and much harder task.

Mitigation:

- Keep v0 fixed to isolated sign classification.
- Document non-goals clearly.
- Treat phrase/sequence work as stretch scope only.

### Risk: Ethical Misframing

ASL recognition can be misrepresented as replacing human interpretation.

Mitigation:

- Use accurate language.
- Work with signers where possible.
- Keep the model's uncertainty and vocabulary limitations visible.

### Risk: License Ambiguity

WLASL has non-commercial restrictions.

Mitigation:

- Keep this project separate from commercial product code.
- Document dataset licenses before publishing results.

## 10. Deferred Decisions

These are not blockers for Phase 1. They should be resolved when the relevant phase approaches.

1. If local V-JEPA 2 feature extraction is too slow, choose the first GPU fallback provider.
2. After the first baseline exists, decide whether to sync local metrics to W&B.
3. After the inference CLI works, decide how polished the Streamlit demo should be.
4. After results exist, decide the final public writeup format.

## 11. Definition of Done for v0

v0 is complete when:

- the dataset manifest is reproducible;
- the signer-independent split is verified;
- V-JEPA 2 features are cached;
- mean-pool and attentive probes are trained;
- signer-independent top-1 and top-5 metrics are reported;
- diagnostics identify major failure modes;
- at least one human-review queue and correction schema is generated;
- at least one supervised fine-tuning pass is implemented;
- limitations and non-goals are clearly documented;
- a local inference path exists for a new isolated-sign clip.

## 12. Current Decisions

Confirmed:

- v0 is isolated sign recognition, not continuous ASL translation.
- V-JEPA 2 is the starting encoder family.
- The encoder starts frozen.
- Signer-independent accuracy is the primary evaluation standard.
- The project should be structured as a learning project around video encoders.
- The first dataset path is ASL Citizen unless access or local feasibility blocks it.
- WLASL100 is a secondary benchmark path, not the default clean-data path.
- The project should be local-first and cloud-assisted only where needed.
- Annotation should be designed but not immediately activated because signer collaborators are not available yet.
- Label Studio is the preferred full annotation UI once CSV review is not enough.
- SFT/RL-style post-training should be included as an educational later track.
- Local metrics are the default tracking layer; W&B is optional through config later.
- The first ASL Citizen subset should be a balanced 100-sign subset selected by usable clip count and signer coverage.
- The v0 performance target is 60% top-1 and 85% top-5 on held-out signers, subject to revision after subset inspection.
- The first demo should be a CLI inference path, followed by a Streamlit upload demo.
- The timeline is phase-gated rather than date-gated.

Deferred:

- first GPU fallback provider if local encoder runs are too slow
- W&B activation timing
- final public writeup format

## 13. References

- ASL Citizen project: https://www.microsoft.com/en-us/research/project/asl-citizen/
- ASL Citizen dataset description: https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/
- ASL Citizen paper: https://openreview.net/forum?id=zbEYTg2F1U
- WLASL homepage: https://dxli94.github.io/WLASL/
- PopSign ASL dataset: https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/index.html
- Label Studio: https://labelstud.io/
- W&B experiment tracking: https://docs.wandb.ai/models/track
