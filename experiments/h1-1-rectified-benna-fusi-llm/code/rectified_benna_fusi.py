"""
Rectified Asymmetric Benna-Fusi Episodic Buffer & Consolidation Gate (H1.1)
---------------------------------------------------------------------------
Eliminates the reverse consolidation leak of symmetric Benna-Fusi diffusive coupling
(Memini, arXiv:2605.05097) by enforcing forward-only synaptic consolidation with
fast-variable saturation (biological spacing effect):

    flow    = coupling * max(0.0, u_fast - u_slow)
    du_fast = (-u_fast / tau_fast - flow) * dt
    du_slow = (-u_slow / tau_slow + flow) * dt
    u_fast  = min(u_fast + 1.0, u_fast_cap)   # on observation

Zero PyTorch dependency — runs purely on Python + NumPy so it can be unit-tested
on CPU and plugged directly into any LLM training or agent loop.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class EpisodicEntry:
    key_id: str
    question: str
    answer: str
    embedding: Optional[np.ndarray] = None  # optional normalized query embedding
    u_fast: float = 1.0
    u_slow: float = 0.0
    ready: bool = False
    consolidated: bool = False
    seen_count: int = 1
    first_step: int = 0
    last_step: int = 0
    metadata: Dict = field(default_factory=dict)


class RectifiedBennaFusiBuffer:
    """
    External episodic buffer implementing:
      - mode="rectified_bf": Forward-only asymmetric consolidation + fast saturation (H1.1)
      - mode="symmetric_bf": Standard symmetric Benna-Fusi diffusive coupling (baseline)
      - mode="single_tau":   Single-timescale exponential decay (ablation)
    """

    def __init__(
        self,
        mode: str = "rectified_bf",
        tau_fast: float = 4.0,
        tau_slow: float = 300.0,
        coupling: float = 0.06,
        u_fast_cap: float = 1.05,
        tau_single: float = 18.0,
        cons_thresh: float = 0.290,
        prune_thresh: float = 0.015,
        prune_enabled: bool = True,
    ):
        assert mode in ("rectified_bf", "symmetric_bf", "single_tau"), f"Invalid mode: {mode}"
        self.mode = mode
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.coupling = coupling
        self.u_fast_cap = u_fast_cap
        self.tau_single = tau_single
        self.cons_thresh = cons_thresh
        self.prune_thresh = prune_thresh
        self.prune_enabled = prune_enabled

        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: set = set()
        self.step_counter: int = 0

    def tick(self, dt: float = 1.0) -> None:
        """Advance consolidation dynamics by one logical time step."""
        self.step_counter += 1
        for e in self.entries.values():
            if self.mode == "rectified_bf":
                flow = self.coupling * max(0.0, e.u_fast - e.u_slow)
                du_fast = (-e.u_fast / self.tau_fast - flow) * dt
                du_slow = (-e.u_slow / self.tau_slow + flow) * dt
                e.u_fast = max(0.0, e.u_fast + du_fast)
                e.u_slow = max(0.0, e.u_slow + du_slow)
            elif self.mode == "symmetric_bf":
                du_fast = (-e.u_fast / self.tau_fast + self.coupling * (e.u_slow - e.u_fast)) * dt
                du_slow = (-e.u_slow / self.tau_slow + self.coupling * (e.u_fast - e.u_slow)) * dt
                e.u_fast = max(0.0, e.u_fast + du_fast)
                e.u_slow = max(0.0, e.u_slow + du_slow)
            elif self.mode == "single_tau":
                e.u_fast = max(0.0, e.u_fast * float(np.exp(-dt / self.tau_single)))
                e.u_slow = e.u_fast

            if (not e.consolidated) and (e.u_slow >= self.cons_thresh):
                e.ready = True

    def observe(
        self,
        key_id: str,
        question: str,
        answer: str,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
    ) -> EpisodicEntry:
        """Record an incoming observation in the fast episodic buffer."""
        if key_id in self.consolidated_ids:
            # Already consolidated into long-term sparse memory slots
            return EpisodicEntry(key_id=key_id, question=question, answer=answer, consolidated=True)

        if key_id in self.entries:
            e = self.entries[key_id]
            e.seen_count += 1
            e.last_step = self.step_counter
            if self.u_fast_cap is not None and self.mode != "single_tau":
                e.u_fast = min(e.u_fast + 1.0, self.u_fast_cap)
            else:
                e.u_fast += 1.0
            if self.mode == "single_tau":
                e.u_slow = e.u_fast
                if e.u_slow >= self.cons_thresh:
                    e.ready = True
            return e

        entry = EpisodicEntry(
            key_id=key_id,
            question=question,
            answer=answer,
            embedding=embedding,
            u_fast=1.0,
            u_slow=0.0 if self.mode != "single_tau" else 1.0,
            first_step=self.step_counter,
            last_step=self.step_counter,
            metadata=metadata or {},
        )
        self.entries[key_id] = entry
        return entry

    def sleep_cycle(self) -> Tuple[List[EpisodicEntry], int]:
        """
        Asynchronous consolidation & pruning step:
          - Returns entries ready to migrate into Sparse Memory Layer slots.
          - Prunes faded transient/bursty distractors below prune_thresh.
        """
        to_consolidate: List[EpisodicEntry] = []
        to_delete: List[str] = []
        pruned_count = 0

        for kid, e in self.entries.items():
            if (not e.consolidated) and (e.ready or e.u_slow >= self.cons_thresh):
                e.consolidated = True
                to_consolidate.append(e)
                self.consolidated_ids.add(kid)
                if self.prune_enabled:
                    to_delete.append(kid)
            elif self.prune_enabled and (e.u_fast < self.prune_thresh) and (e.u_slow < self.prune_thresh):
                to_delete.append(kid)
                pruned_count += 1

        for kid in to_delete:
            self.entries.pop(kid, None)

        return to_consolidate, pruned_count


if __name__ == "__main__":
    # Built-in self-test verifying spacing effect:
    # Spaced core facts (4 hits spaced 80 steps apart) MUST consolidate;
    # Bursty distractors (3 hits in 5 steps) MUST be rejected & pruned.
    buf = RectifiedBennaFusiBuffer(
        mode="rectified_bf", tau_fast=4.0, tau_slow=300.0,
        coupling=0.06, u_fast_cap=1.05, cons_thresh=0.290, prune_thresh=0.015
    )
    consolidated_keys = []
    for step in range(400):
        buf.tick(1.0)
        if step in (10, 90, 170, 250):
            buf.observe("core_fact_1", "Who proposed CLS?", "McClelland et al.")
        if step in (20, 22, 24):
            buf.observe("burst_noise_1", "Temp debug error?", "Port 8080 busy")
        if step == 50:
            buf.observe("oneoff_noise_1", "Weather today?", "Cloudy")
        if (step + 1) % 50 == 0:
            batch, _ = buf.sleep_cycle()
            consolidated_keys.extend([e.key_id for e in batch])

    assert "core_fact_1" in consolidated_keys, f"Core fact failed to consolidate: {consolidated_keys}"
    assert "burst_noise_1" not in consolidated_keys, f"Bursty noise leaked through gate: {consolidated_keys}"
    assert "oneoff_noise_1" not in consolidated_keys, f"One-off noise leaked through gate: {consolidated_keys}"
    print("SELF-TEST PASSED: RectifiedBennaFusiBuffer consolidated core_fact_1 and rejected burst/one-off noise.")
