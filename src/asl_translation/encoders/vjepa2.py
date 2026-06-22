"""Frozen V-JEPA 2 video encoder wrapper for the Phase 1 smoke test.

The wrapper keeps the model in eval mode and runs inference under ``no_grad``.
Phase 1 never trains, so no optimiser or gradient path exists here.
"""

from __future__ import annotations

import torch

DEFAULT_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"

# Expected for the ViT-L fpc64-256 checkpoint:
#   64 frames / 2-frame tubelets = 32 temporal steps
#   256 / 16 = 16 spatial patches per side
#   32 * 16 * 16 = 8192 tokens, 1024-dim each
EXPECTED_OUTPUT_SHAPE = (1, 8192, 1024)


class VJEPA2Encoder:
    """Loads and runs a frozen V-JEPA 2 encoder on a single decoded clip."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cpu",
                 dtype: torch.dtype = torch.float32):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.processor = None
        self.model = None

    def load(self) -> None:
        """Load the video processor and frozen model onto the target device."""
        from transformers import AutoModel, AutoVideoProcessor

        self.processor = AutoVideoProcessor.from_pretrained(self.model_id)

        model_kwargs: dict = {"attn_implementation": "sdpa"}
        # device_map="auto" is convenient on CUDA but can place modules on
        # unexpected devices on Mac; place the model explicitly off-CUDA.
        if self.device == "cuda":
            model_kwargs["device_map"] = "auto"
            model_kwargs["torch_dtype"] = self.dtype

        model = AutoModel.from_pretrained(self.model_id, **model_kwargs)

        if self.device != "cuda":
            model = model.to(device=self.device, dtype=self.dtype)

        model.eval()
        self.model = model

    @torch.no_grad()
    def encode(self, frames) -> torch.Tensor:
        """Run preprocessing + inference, returning the encoder feature tensor.

        ``frames`` is a tensor of shape ``[num_frames, H, W, C]`` from the decoder.
        Returns ``outputs.last_hidden_state`` (or the first tensor output if the
        model exposes features under a different attribute).
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("call load() before encode()")

        inputs = self.processor(frames, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        if self.dtype != torch.float32:
            inputs = inputs.to(self.dtype)

        outputs = self.model(**inputs)

        features = getattr(outputs, "last_hidden_state", None)
        if features is None:
            # Fall back to the first tensor in the output if the attribute name differs.
            if isinstance(outputs, (tuple, list)) and outputs:
                features = outputs[0]
            else:
                raise RuntimeError(
                    "model output does not expose last_hidden_state; "
                    f"got type {type(outputs).__name__}"
                )
        return features
