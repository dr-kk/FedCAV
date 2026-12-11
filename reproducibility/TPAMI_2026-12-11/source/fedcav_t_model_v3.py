"""FedCAV-T v3: CLS-level state-conditioned adaptation with prototype cross-attention.

This experimental implementation uses the same raw-CLS -> state adapter ->
prototype attention -> output normalization path for video and replay features.
Validate with controlled multi-seed experiments before making performance claims.
"""
from typing import Optional, Dict

import torch
import torch.nn as nn
from transformers import TimesformerForVideoClassification


class FedCAVTModel(nn.Module):
    def __init__(
        self,
        backbone: TimesformerForVideoClassification,
        state_dim: int = 4,
        adapter_dim: int = 192,
        num_heads: int = 8,
        num_labels: int = 101,
    ):
        super().__init__()
        self.timesformer = backbone.timesformer
        self.classifier = backbone.classifier
        hidden = int(backbone.config.hidden_size)
        if hidden % num_heads != 0:
            raise ValueError(f"hidden_size={hidden} must be divisible by num_heads={num_heads}")

        self.state_dim = state_dim
        self.hidden_size = hidden
        self.num_labels = num_labels

        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, hidden),
        )
        self.temporal_norm = nn.LayerNorm(hidden)
        self.temporal_gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
        )
        self.temporal_delta = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.prototype_norm = nn.LayerNorm(hidden)
        self.prototype_attention = nn.MultiheadAttention(
            hidden, num_heads, batch_first=True
        )
        self.output_norm = nn.LayerNorm(hidden)

        # Identity-preserving residual adapter initialization.
        nn.init.zeros_(self.temporal_delta[-1].weight)
        nn.init.zeros_(self.temporal_delta[-1].bias)

    @classmethod
    def from_pretrained(
        cls,
        model_name="facebook/timesformer-base-finetuned-k400",
        num_labels=101,
        state_dim=4,
        adapter_dim=192,
        num_heads=8,
    ):
        base = TimesformerForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        )
        return cls(
            base,
            state_dim=state_dim,
            adapter_dim=adapter_dim,
            num_heads=num_heads,
            num_labels=num_labels,
        )

    def _expand_state(self, state, batch, device, dtype):
        if state is None:
            return torch.zeros(batch, self.state_dim, device=device, dtype=dtype)
        state = torch.as_tensor(state, device=device, dtype=dtype)
        if state.ndim == 1:
            state = state.unsqueeze(0).expand(batch, -1)
        if state.shape != (batch, self.state_dim):
            raise ValueError(
                f"client_state must be [B,{self.state_dim}] or "
                f"[{self.state_dim}], got {tuple(state.shape)}"
            )
        return state

    def forward_from_features(
        self,
        raw_features: torch.Tensor,
        client_state=None,
        prototype_features=None,
    ) -> Dict[str, torch.Tensor]:
        """Process stored raw TimeSformer CLS vectors through the shared path."""
        if raw_features.ndim != 2 or raw_features.shape[-1] != self.hidden_size:
            raise ValueError(f"raw_features must be [B,{self.hidden_size}]")

        batch = raw_features.shape[0]
        state = self._expand_state(
            client_state, batch, raw_features.device, raw_features.dtype
        )
        state_emb = self.state_encoder(state)

        gate = self.temporal_gate(torch.cat([raw_features, state_emb], dim=-1))
        delta = self.temporal_delta(
            self.temporal_norm(raw_features + state_emb)
        )
        adapted = raw_features + gate * delta

        query = adapted.unsqueeze(1)
        context = torch.zeros_like(query)

        if prototype_features is not None:
            memory = torch.as_tensor(
                prototype_features,
                device=raw_features.device,
                dtype=raw_features.dtype,
            )
            if memory.ndim == 2:
                memory = memory.unsqueeze(0).expand(batch, -1, -1)
            if (
                memory.ndim != 3
                or memory.shape[0] != batch
                or memory.shape[-1] != self.hidden_size
                or memory.shape[1] == 0
            ):
                raise ValueError(
                    "prototype_features must be non-empty [N,H] or [B,N,H]"
                )
            memory = self.prototype_norm(memory)
            context, _ = self.prototype_attention(
                query=query,
                key=memory,
                value=memory,
                need_weights=False,
            )

        final = self.output_norm(query + context).squeeze(1)
        return {
            "features": final,
            "logits": self.classifier(final),
            "prototype_context": context.squeeze(1),
            "state_embedding": state_emb,
            "adapted_features": adapted,
        }

    def forward_features(
        self,
        pixel_values: torch.Tensor,
        client_state: Optional[torch.Tensor] = None,
        prototype_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoded = self.timesformer(pixel_values=pixel_values)
        raw_cls = encoded.last_hidden_state[:, 0, :]
        fused = self.forward_from_features(
            raw_features=raw_cls,
            client_state=client_state,
            prototype_features=prototype_features,
        )
        fused["raw_features"] = raw_cls
        return fused

    def forward(self, pixel_values, client_state=None, prototype_features=None):
        return self.forward_features(pixel_values, client_state, prototype_features)
