"""
Key-Aligned Sparse Key-Value Memory Layer for HuggingFace Decoder LLMs (PyTorch)
--------------------------------------------------------------------------------
Implements a lightweight, injectable Sparse Memory Layer (inspired by Berges et al., 2024
and Sparse Memory Finetuning, Lin et al., 2025, arXiv:2510.15103) with H1.1 enhancements:
  1. Background pretraining slot usage calibration (TF-IDF relative importance protection).
  2. Key-Aligned Sparse Slot Allocation during sleep consolidation (preventing random-key
     slot collisions when migrating consolidated memories from external buffer to weights).
  3. Gradient-masked sparse slot updates with frozen dense Transformer backbone.
"""

from typing import Iterable, List, Optional, Set, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseKeyValueMemoryLayer(nn.Module):
    """
    Parallel residual Sparse Key-Value Memory module injected alongside a Transformer MLP.
    Output: h_out = h_mlp + gate * SparseMemory(h_in)
    """

    def __init__(
        self,
        hidden_size: int,
        num_slots: int = 4096,
        top_k: int = 8,
        temperature: float = 12.0,
        init_gate: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_slots = num_slots
        self.top_k = top_k
        self.temperature = temperature

        # Keys are unit-normalized at routing time; Values start at 0 so initial model behavior is unchanged
        init_keys = F.normalize(torch.randn(num_slots, hidden_size), dim=-1)
        self.mem_keys = nn.Parameter(init_keys, requires_grad=False)
        self.mem_vals = nn.Parameter(torch.zeros(num_slots, hidden_size), requires_grad=True)
        self.residual_gate = nn.Parameter(torch.tensor(float(init_gate)), requires_grad=False)

        # Background pretraining slot activation counts (Laplace-smoothed) for TF-IDF protection
        self.register_buffer("bg_slot_counts", torch.ones(num_slots, dtype=torch.float32))
        self.allocated_slots: Set[int] = set()
        self.active_update_mask: Optional[torch.Tensor] = None  # bool mask (num_slots,)
        self._calibrating_bg: bool = False

    def set_bg_calibration(self, enabled: bool) -> None:
        self._calibrating_bg = enabled

    def set_allowed_update_slots(self, slot_indices: Optional[Iterable[int]]) -> None:
        """Restrict gradients on mem_vals strictly to the specified slot indices."""
        if slot_indices is None:
            self.active_update_mask = None
            return
        mask = torch.zeros(self.num_slots, dtype=torch.bool, device=self.mem_vals.device)
        idx = list(slot_indices)
        if idx:
            mask[idx] = True
        self.active_update_mask = mask

    def apply_gradient_mask(self) -> None:
        """Zero out gradients for all non-allowed memory slots before optimizer.step()."""
        if self.mem_vals.grad is not None and self.active_update_mask is not None:
            self.mem_vals.grad.mul_(self.active_update_mask.unsqueeze(-1))

    @torch.no_grad()
    def select_tfidf_slots(self, hidden_states: torch.Tensor, top_t_ratio: float = 0.5) -> List[int]:
        """
        Standard Sparse Memory Finetuning (Lin et al., 2025):
        Rank batch-activated slots by TF-IDF relative to background pretraining usage.
        """
        q = F.normalize(hidden_states.reshape(-1, self.hidden_size).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)
        scores = torch.matmul(q, k_norm.t())
        _, idx = torch.topk(scores, k=self.top_k, dim=-1)
        batch_counts = torch.bincount(idx.reshape(-1), minlength=self.num_slots).float()
        active = torch.nonzero(batch_counts > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return []
        tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** 1.15)
        n_keep = max(1, int(round(active.numel() * top_t_ratio)))
        top_pos = torch.topk(tfidf, k=min(n_keep, active.numel())).indices
        return active[top_pos].tolist()

    @torch.no_grad()
    def allocate_key_aligned_slots(self, query_centroids: torch.Tensor) -> List[int]:
        """
        H1.1 Key-Aligned Sparse Slot Allocation:
        For each consolidated episodic fact centroid (N, hidden_size), allocate the
        lowest background-pretraining-usage free slot and align its key to the centroid.
        """
        centroids = F.normalize(query_centroids.to(self.mem_keys.device, dtype=self.mem_keys.dtype), dim=-1)
        order = torch.argsort(self.bg_slot_counts, descending=False).tolist()
        free_slots = [s for s in order if s not in self.allocated_slots]

        assigned: List[int] = []
        for i in range(centroids.shape[0]):
            if not free_slots:
                break
            slot_id = free_slots.pop(0)
            self.allocated_slots.add(slot_id)
            self.mem_keys.data[slot_id] = centroids[i]
            assigned.append(slot_id)
        return assigned

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        bsz, seq_len, dim = hidden_states.shape
        q = F.normalize(hidden_states.reshape(-1, dim).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)

        scores = torch.matmul(q, k_norm.t())  # (B*T, M)
        top_scores, top_idx = torch.topk(scores, k=self.top_k, dim=-1)

        if self._calibrating_bg and not self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_slots).to(self.bg_slot_counts.dtype)
                self.bg_slot_counts.add_(counts)

        weights = F.softmax(top_scores * self.temperature, dim=-1).to(self.mem_vals.dtype)  # (B*T, k)
        selected_vals = self.mem_vals[top_idx]  # (B*T, k, D)
        mem_out = torch.sum(selected_vals * weights.unsqueeze(-1), dim=1)
        mem_out = (self.residual_gate * mem_out).reshape(bsz, seq_len, dim).to(orig_dtype)
        return mem_out


class MemoryAugmentedMLPWrapper(nn.Module):
    """Wraps an existing HuggingFace decoder layer's MLP with a parallel SparseKeyValueMemoryLayer."""

    def __init__(self, orig_mlp: nn.Module, sparse_mem: SparseKeyValueMemoryLayer):
        super().__init__()
        self.orig_mlp = orig_mlp
        self.sparse_mem = sparse_mem
        self.last_input_centroid: Optional[torch.Tensor] = None
        self._capture_centroid: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._capture_centroid:
            with torch.no_grad():
                # Mean-pool over sequence tokens to represent the fact's hidden-state query centroid
                self.last_input_centroid = x.detach().mean(dim=1)  # (B, D)
        return self.orig_mlp(x) + self.sparse_mem(x)


def inject_sparse_memory_layers(
    model: nn.Module,
    layer_indices: Optional[List[int]] = None,
    num_slots: int = 4096,
    top_k: int = 8,
) -> Tuple[List[SparseKeyValueMemoryLayer], List[MemoryAugmentedMLPWrapper]]:
    """
    Freezes all base LLM weights and injects trainable SparseKeyValueMemoryLayer modules
    in parallel with decoder MLP blocks at specified layer indices (default: L//2 and 3*L//4).
    Supports Qwen2 / Llama / Mistral HuggingFace architectures (`model.model.layers`).
    """
    for p in model.parameters():
        p.requires_grad = False

    layers = model.model.layers
    n_layers = len(layers)
    if layer_indices is None:
        layer_indices = [n_layers // 2, (3 * n_layers) // 4]

    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    mem_modules: List[SparseKeyValueMemoryLayer] = []
    wrappers: List[MemoryAugmentedMLPWrapper] = []

    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(
            hidden_size=hidden_size, num_slots=num_slots, top_k=top_k
        ).to(device=device, dtype=dtype)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem)
        wrappers.append(wrapper)

    return mem_modules, wrappers
