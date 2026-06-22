#!/usr/bin/env python3
"""Phase 1 environment proof: run one video clip through frozen V-JEPA 2.

This is a smoke test, not a training run. It proves the environment can decode a
clip, preprocess it, run the frozen encoder, and return an embedding tensor, then
records exactly what happened in a JSON artifact.

Usage:
    python scripts/smoke_test_vjepa2.py --video path/to/sample.mp4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
from pathlib import Path

# Make ``src/`` importable when run directly (no install required).
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from asl_translation.encoders.vjepa2 import (  # noqa: E402
    DEFAULT_MODEL_ID,
    EXPECTED_OUTPUT_SHAPE,
    VJEPA2Encoder,
)
from asl_translation.utils.env import (  # noqa: E402
    dtype_to_str,
    probe_environment,
    resolve_device,
    resolve_dtype,
    safer_dtype,
)
from asl_translation.video.decode import decode_clip  # noqa: E402

# A small, openly-hosted sample clip so the script runs with zero local setup.
DEFAULT_SAMPLE_VIDEO = (
    "https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/"
    "archery/-Qz25rXdMjE_000014_000024.mp4"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 V-JEPA 2 smoke test")
    parser.add_argument(
        "--video",
        default=DEFAULT_SAMPLE_VIDEO,
        help="Path or URL to a sample video clip (defaults to a hosted sample).",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id.")
    parser.add_argument("--frames", type=int, default=64, help="Number of frames to sample.")
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"]
    )
    parser.add_argument(
        "--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"]
    )
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "artifacts" / "smoke_tests"),
        help="Directory for the JSON artifact.",
    )
    parser.add_argument(
        "--save-features",
        default="false",
        choices=["true", "false"],
        help="If true, save a small .pt feature file alongside the artifact.",
    )
    return parser.parse_args(argv)


def _timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def _write_artifact(output_dir: Path, payload: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{payload['timestamp']}_vjepa2_smoke.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def _run_inference(encoder: VJEPA2Encoder, frames) -> tuple[torch.Tensor, float]:
    start = time.perf_counter()
    features = encoder.encode(frames)
    if encoder.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return features, elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    save_features = args.save_features == "true"

    env = probe_environment()
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    timestamp = _timestamp()
    artifact: dict = {
        "phase": "phase_1_environment_proof",
        "success": False,
        "timestamp": timestamp,
        "model": args.model,
        "video": args.video,
        "device": device,
        "dtype": dtype_to_str(dtype),
        "frames_requested": args.frames,
        "output_shape": None,
        "expected_shape": list(EXPECTED_OUTPUT_SHAPE),
        "shape_matches_expectation": None,
        "elapsed_seconds_total": None,
        "elapsed_seconds_model_load": None,
        "elapsed_seconds_decode": None,
        "elapsed_seconds_inference": None,
        "torch_version": env.torch_version,
        "transformers_version": env.transformers_version,
        "torchcodec_available": env.torchcodec_available,
        "cuda_available": env.cuda_available,
        "mps_available": env.mps_available,
        "failure_stage": None,
        "dtype_attempts": [],
        "error": None,
    }

    print("Phase 1 V-JEPA2 smoke test")
    print(f"Model: {args.model}")
    print(f"Video: {args.video}")
    print(f"Device: {device}")
    print(f"DType: {artifact['dtype']}")
    print(f"Frames: {args.frames}")

    total_start = time.perf_counter()
    stage = "decode"
    try:
        # --- Decode ------------------------------------------------------------
        decode_start = time.perf_counter()
        clip = decode_clip(args.video, num_frames=args.frames)
        artifact["elapsed_seconds_decode"] = round(time.perf_counter() - decode_start, 4)
        artifact["frames_total_in_clip"] = clip.total_frames

        # --- Model load --------------------------------------------------------
        stage = "model_load"
        load_start = time.perf_counter()
        encoder = VJEPA2Encoder(model_id=args.model, device=device, dtype=dtype)
        encoder.load()
        artifact["elapsed_seconds_model_load"] = round(time.perf_counter() - load_start, 4)

        # --- Inference (with one safer-dtype retry) ----------------------------
        stage = "inference"
        features = None
        infer_seconds = None
        last_error: Exception | None = None
        current_dtype = dtype
        while True:
            try:
                features, infer_seconds = _run_inference(encoder, clip.frames)
                artifact["dtype_attempts"].append(
                    {"dtype": dtype_to_str(current_dtype), "ok": True}
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry path records both attempts
                artifact["dtype_attempts"].append(
                    {"dtype": dtype_to_str(current_dtype), "ok": False, "error": str(exc)}
                )
                last_error = exc
                fallback = safer_dtype(current_dtype)
                if fallback is None:
                    raise
                print(
                    f"Inference failed on {dtype_to_str(current_dtype)} "
                    f"({exc}); retrying with {dtype_to_str(fallback)}."
                )
                current_dtype = fallback
                encoder = VJEPA2Encoder(model_id=args.model, device=device, dtype=fallback)
                encoder.load()

        del last_error  # surfaced via dtype_attempts if a retry occurred

        # --- Record results ----------------------------------------------------
        artifact["dtype"] = dtype_to_str(current_dtype)
        artifact["elapsed_seconds_inference"] = round(infer_seconds, 4)
        output_shape = list(features.shape)
        artifact["output_shape"] = output_shape
        artifact["shape_matches_expectation"] = (
            tuple(output_shape) == EXPECTED_OUTPUT_SHAPE
        )
        artifact["feature_dtype"] = str(features.dtype).replace("torch.", "")
        artifact["success"] = True

        if save_features:
            feat_path = output_dir / f"{timestamp}_vjepa2_features.pt"
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(features.detach().to("cpu", torch.float32), feat_path)
            artifact["features_path"] = str(feat_path)

    except Exception as exc:  # noqa: BLE001 - top-level smoke-test guard
        artifact["failure_stage"] = stage
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        artifact["traceback"] = traceback.format_exc()

    artifact["elapsed_seconds_total"] = round(time.perf_counter() - total_start, 4)

    artifact_path = _write_artifact(output_dir, artifact)

    # --- Console summary -------------------------------------------------------
    print(f"Output shape: {artifact['output_shape']}")
    if artifact["shape_matches_expectation"] is False and artifact["success"]:
        print(f"WARNING: shape differs from expected {list(EXPECTED_OUTPUT_SHAPE)}")
    print(f"Inference seconds: {artifact['elapsed_seconds_inference']}")
    print(f"Artifact: {artifact_path}")
    if artifact["success"]:
        print("SUCCESS")
        return 0
    print(f"FAILURE at stage: {artifact['failure_stage']}")
    print(f"Error: {artifact['error']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
