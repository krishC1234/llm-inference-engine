"""Load and run a causal language model."""
from __future__ import annotations

import torch

from ..config import ModelConfig
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelRunner:
    def __init__(self, model, config: ModelConfig, tokenizer=None, device: str = "cuda"):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def load(cls, model_name: str, device: str = "cuda") -> "ModelRunner":
        """Load the model in evaluation mode and its matching tokenizer."""
        config = ModelConfig.from_hf(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=config.dtype).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(torch.cuda.memory_allocated() / 1e9)  # Report allocated CUDA memory in GB.
        return cls(model, config, tokenizer, device)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the full sequence and return logits of shape (seq_len, vocab_size)."""
        ids = input_ids.to(self.device)
        out = self.model(ids.unsqueeze(0), use_cache=False)
        return out.logits.squeeze(0)
