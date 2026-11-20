"""
Dual-Memory Continual Learning Mechanistic Benchmark (NumPy)
Implements real gradient-based training for:
  1. Full Fine-Tuning (Dense MLP)
  2. Sequential LoRA (Rank-8 adapter on frozen dense backbone)
  3. RAG-Only External Episodic Store (cosine retrieval under crowding)
  4. Direct Sparse Memory Finetuning (TF-IDF-gated slot updates, Lin et al. 2025)
  5. H1: Benna-Fusi Multi-Timescale Consolidation Gate + Async Sparse Slot Migration
  6. H1 Ablation A: Single-Timescale Decay Gate (no slow-fast coupling)
  7. H1 Ablation B: Benna-Fusi Consolidation without External Buffer Pruning
"""

import numpy as np


def normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = normalize_rows(a)
    b_n = normalize_rows(b)
    return a_n @ b_n.T


class DualMemoryNet:
    """
    2-layer Dense MLP (neocortical dense weights) +
    Sparse Key-Value Memory Layer (M slots, top-k routing, Berges et al. / Lin et al. style).
    """

    def __init__(self, d_in=64, d_hid=384, d_out=64, n_slots=512, top_k=4, seed=42):
        rng = np.random.default_rng(seed)
        self.d_in = d_in
        self.d_hid = d_hid
        self.d_out = d_out
        self.n_slots = n_slots
        self.top_k = top_k

        # Dense MLP weights
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_hid))
        self.b1 = np.zeros(d_hid)
        self.W2 = rng.normal(0, np.sqrt(2.0 / d_hid), (d_hid, d_out))
        self.b2 = np.zeros(d_out)

        # Sparse Memory Layer: normalized keys K (M, d_in) and values V (M, d_out)
        self.mem_keys = normalize_rows(rng.normal(0, 1.0, (n_slots, d_in)))
        self.mem_vals = np.zeros((n_slots, d_out))
        self.bg_slot_counts = np.ones(n_slots, dtype=np.float64)  # background pretraining usage

        # Sequential LoRA adapters (rank 8 on W1 and W2)
        r = 8
        self.lora_A1 = rng.normal(0, 0.05, (d_in, r))
        self.lora_B1 = np.zeros((r, d_hid))
        self.lora_A2 = rng.normal(0, 0.05, (d_hid, r))
        self.lora_B2 = np.zeros((r, d_out))

    def clone(self):
        c = DualMemoryNet(self.d_in, self.d_hid, self.d_out, self.n_slots, self.top_k, seed=0)
        for attr in [
            "W1", "b1", "W2", "b2", "mem_keys", "mem_vals", "bg_slot_counts",
            "lora_A1", "lora_B1", "lora_A2", "lora_B2"
        ]:
            setattr(c, attr, getattr(self, attr).copy())
        return c

    def _sparse_route(self, x: np.ndarray):
        # x: (N, d_in)
        scores = x @ self.mem_keys.T  # (N, M)
        idx = np.argpartition(scores, -self.top_k, axis=1)[:, -self.top_k:]  # (N, k)
        top_scores = np.take_along_axis(scores, idx, axis=1)
        # Softmax over top-k with sharp temperature
        s_shift = (top_scores - np.max(top_scores, axis=1, keepdims=True)) * 12.0
        w = np.exp(s_shift)
        w = w / (np.sum(w, axis=1, keepdims=True) + 1e-8)
        return idx, w

    def forward(self, x: np.ndarray, use_lora: bool = False, use_sparse: bool = True):
        W1_eff = self.W1 + (self.lora_A1 @ self.lora_B1 if use_lora else 0.0)
        W2_eff = self.W2 + (self.lora_A2 @ self.lora_B2 if use_lora else 0.0)
        h_pre = x @ W1_eff + self.b1
        h = np.maximum(0.0, h_pre)
        y_dense = h @ W2_eff + self.b2

        if use_sparse:
            idx, w = self._sparse_route(x)
            # Gather memory values: (N, k, d_out)
            v_sel = self.mem_vals[idx]
            y_mem = np.sum(v_sel * w[:, :, None], axis=1)
            y = y_dense + y_mem
        else:
            idx, w = None, None
            y = y_dense
        return y, (h_pre, h, idx, w)

    def pretrain(self, X_pre: np.ndarray, Y_pre: np.ndarray, epochs=180, lr=0.015, batch_size=32, seed=42):
        """Pretrain dense backbone with Adam + record background slot usage distribution."""
        rng = np.random.default_rng(seed)
        n = len(X_pre)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, batch_size):
                t += 1
                b = perm[i:i + batch_size]
                xb, yb = X_pre[b], Y_pre[b]
                y, (h_pre, h, _, _) = self.forward(xb, use_lora=False, use_sparse=False)
                err = (y - yb) / len(xb)
                dW2 = h.T @ err
                db2 = np.sum(err, axis=0)
                dh = err @ self.W2.T
                dh_pre = dh * (h_pre > 0)
                dW1 = xb.T @ dh_pre
                db1 = np.sum(dh_pre, axis=0)
                grads = [dW1, db1, dW2, db2]
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g * g)
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)

        # Record background pretraining slot activations (for TF-IDF gating)
        idx, _ = self._sparse_route(X_pre)
        counts = np.bincount(idx.ravel(), minlength=self.n_slots).astype(np.float64)
        self.bg_slot_counts = counts + 1.0  # Laplace smoothing

    def step_full_ft(self, xb: np.ndarray, yb: np.ndarray, lr=0.35, steps=10):
        for _ in range(steps):
            y, (h_pre, h, _, _) = self.forward(xb, use_lora=False, use_sparse=False)
            err = (y - yb) / len(xb)
            dW2 = h.T @ err
            db2 = np.sum(err, axis=0)
            dh = err @ self.W2.T
            dh_pre = dh * (h_pre > 0)
            dW1 = xb.T @ dh_pre
            db1 = np.sum(dh_pre, axis=0)
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

    def step_lora(self, xb: np.ndarray, yb: np.ndarray, lr=0.45, steps=10):
        for _ in range(steps):
            y, (h_pre, h, _, _) = self.forward(xb, use_lora=True, use_sparse=False)
            err = (y - yb) / len(xb)
            # Gradients for W2 LoRA
            dW2 = h.T @ err
            dA2 = dW2 @ self.lora_B2.T
            dB2 = self.lora_A2.T @ dW2
            # Backprop through W2 + A2@B2
            W2_eff = self.W2 + self.lora_A2 @ self.lora_B2
            dh = err @ W2_eff.T
            dh_pre = dh * (h_pre > 0)
            dW1 = xb.T @ dh_pre
            dA1 = dW1 @ self.lora_B1.T
            dB1 = self.lora_A1.T @ dW1

            self.lora_A2 -= lr * dA2
            self.lora_B2 -= lr * dB2
            self.lora_A1 -= lr * dA1
            self.lora_B1 -= lr * dB1

    def step_sparse_memory(self, xb: np.ndarray, yb: np.ndarray, lr=1.1, steps=24, top_t_ratio=0.65):
        """
        Sparse Memory Finetuning (Lin et al., 2025):
        Rank accessed slots by TF-IDF (batch usage / background pretraining usage)
        and update ONLY the top-t least-interfering slots.
        """
        idx_init, _ = self._sparse_route(xb)
        batch_counts = np.bincount(idx_init.ravel(), minlength=self.n_slots).astype(np.float64)
        active_slots = np.where(batch_counts > 0)[0]
        if len(active_slots) == 0:
            return
        # TF-IDF score: high batch activation relative to background pretraining activation
        tfidf = batch_counts[active_slots] / (self.bg_slot_counts[active_slots] ** 1.15)
        n_keep = max(1, int(np.ceil(len(active_slots) * top_t_ratio)))
        allowed_slots = set(active_slots[np.argsort(tfidf)[-n_keep:]].tolist())

        for _ in range(steps):
            y, (_, _, idx, w) = self.forward(xb, use_lora=False, use_sparse=True)
            err = (y - yb) / len(xb)  # (N, d_out)
            # Accumulate gradient only for allowed sparse memory slots
            grad_v = np.zeros_like(self.mem_vals)
            for i in range(len(xb)):
                for j in range(self.top_k):
                    s = int(idx[i, j])
                    if s in allowed_slots:
                        grad_v[s] += w[i, j] * err[i]
            self.mem_vals -= lr * grad_v


class EpisodicBuffer:
    """
    External episodic memory store supporting:
      - RAG-only mode (append everything, cosine retrieval)
      - Benna-Fusi coupled fast/slow synaptic consolidation (Pattichis & Dovrolis, 2026)
      - Single-timescale ablation (simple exponential decay)
    """

    def __init__(self, mode="benna_fusi", tau_fast=4.0, tau_slow=40.0, coupling=0.18,
                 tau_single=10.0, cons_thresh=0.72, prune_thresh=0.06, prune_enabled=True, u_fast_cap=None):
        self.mode = mode
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.coupling = coupling
        self.tau_single = tau_single
        self.cons_thresh = cons_thresh
        self.prune_thresh = prune_thresh
        self.prune_enabled = prune_enabled
        self.u_fast_cap = u_fast_cap
        # entries: list of dicts {key_id, x, y, u_fast, u_slow, consolidated}
        self.entries = []
        self.id_to_idx = {}

    def tick_decay(self, dt=1.0):
        for e in self.entries:
            if self.mode == "benna_fusi":
                uf, us = e["u_fast"], e["u_slow"]
                duf = (-uf / self.tau_fast + self.coupling * (us - uf)) * dt
                dus = (-us / self.tau_slow + self.coupling * (uf - us)) * dt
                e["u_fast"] = max(0.0, uf + duf)
                e["u_slow"] = max(0.0, us + dus)
            elif self.mode == "rectified_benna_fusi":
                # Asymmetric consolidation: forward flow only when u_fast > u_slow (no reverse leak)
                uf, us = e["u_fast"], e["u_slow"]
                flow = self.coupling * max(0.0, uf - us)
                duf = (-uf / self.tau_fast - flow) * dt
                dus = (-us / self.tau_slow + flow) * dt
                e["u_fast"] = max(0.0, uf + duf)
                e["u_slow"] = max(0.0, us + dus)
                if e["u_slow"] >= self.cons_thresh:
                    e["ready"] = True
            elif self.mode == "single_tau":
                e["u_fast"] = max(0.0, e["u_fast"] * np.exp(-dt / self.tau_single))
                e["u_slow"] = e["u_fast"]
                if e["u_slow"] >= self.cons_thresh:
                    e["ready"] = True

    def observe(self, key_id: int, x: np.ndarray, y: np.ndarray):
        if key_id in self.id_to_idx:
            e = self.entries[self.id_to_idx[key_id]]
            e["u_fast"] = min(e["u_fast"] + 1.0, self.u_fast_cap) if self.u_fast_cap is not None else e["u_fast"] + 1.0
            if self.mode == "single_tau":
                e["u_slow"] = e["u_fast"]
                if e["u_slow"] >= self.cons_thresh:
                    e["ready"] = True
        else:
            idx = len(self.entries)
            self.entries.append({
                "key_id": key_id,
                "x": x.copy(),
                "y": y.copy(),
                "u_fast": 1.0,
                "u_slow": 0.0 if "benna_fusi" in self.mode else 1.0,
                "consolidated": False, "ready": False,
            })
            self.id_to_idx[key_id] = idx

    def sleep_cycle(self):
        """
        Select items whose slow consolidation variable exceeds threshold for
        asynchronous parametric migration, and prune faded transient noise.
        """
        to_consolidate = []
        kept = []
        for e in self.entries:
            if self.mode == "rag_only":
                kept.append(e)
                continue
            if (not e["consolidated"]) and (e["ready"] or e["u_slow"] >= self.cons_thresh):
                e["consolidated"] = True
                to_consolidate.append((e["x"], e["y"]))
                # Once consolidated into sparse parameters, remove from external buffer if pruning enabled
                if not self.prune_enabled:
                    kept.append(e)
            else:
                if self.prune_enabled and (e["u_fast"] < self.prune_thresh) and (e["u_slow"] < self.prune_thresh):
                    continue  # Prune faded transient distractor
                kept.append(e)
        self.entries = kept
        self.id_to_idx = {e["key_id"]: i for i, e in enumerate(self.entries)}
        return to_consolidate

    def retrieve(self, q: np.ndarray, sim_threshold=0.62, top_k=4):
        """Top-k similarity-weighted external retrieval (models RAG context crowding)."""
        if not self.entries:
            return None, 0.0
        K = np.stack([e["x"] for e in self.entries], axis=0)
        sims = K @ q
        k = min(top_k, len(sims))
        idx = np.argpartition(sims, -k)[-k:]
        top_s = sims[idx]
        valid = top_s >= sim_threshold
        if not np.any(valid):
            return None, float(np.max(top_s))
        idx = idx[valid]
        top_s = top_s[valid]
        w = np.exp((top_s - np.max(top_s)) * 8.0)
        w = w / (np.sum(w) + 1e-8)
        V = np.stack([self.entries[int(i)]["y"] for i in idx], axis=0)
        y_agg = np.sum(V * w[:, None], axis=0)
        return y_agg, float(np.max(top_s))


def generate_benchmark_data(seed=42, d=64, n_pre=200, n_core=120, n_transient=480, n_confuse=200):
    """
    Constructs a controlled streaming fact-association benchmark:
      - n_pre=200 pretraining facts (representing general pretrained knowledge)
      - n_core=120 recurring core continual facts (first 40 are 'early core' introduced in steps 1-200)
      - n_transient=480 one-off transient distractor facts
      - n_confuse=200 near-neighbor confusable facts (cosine ~0.78-0.88 to early core keys, testing functional forgetting)
    Total stream length: ~1,100 observations over 800 logical steps.
    """
    rng = np.random.default_rng(seed)

    # Pretraining facts
    X_pre = normalize_rows(rng.normal(0, 1.0, (n_pre, d)))
    Y_pre = normalize_rows(rng.normal(0, 1.0, (n_pre, d)))

    # Core continual facts (orthogonalized somewhat from pretraining)
    X_core = normalize_rows(rng.normal(0, 1.0, (n_core, d)))
    Y_core = normalize_rows(rng.normal(0, 1.0, (n_core, d)))

    # Transient one-off facts
    X_trans = normalize_rows(rng.normal(0, 1.0, (n_transient, d)))
    Y_trans = normalize_rows(rng.normal(0, 1.0, (n_transient, d)))

    # Near-neighbor confusable facts (crowding around early core facts 0..39)
    X_conf = np.zeros((n_confuse, d))
    Y_conf = normalize_rows(rng.normal(0, 1.0, (n_confuse, d)))
    for i in range(n_confuse):
        target = i % 40
        noise = rng.normal(0, 0.045, d)
        X_conf[i] = normalize_rows((X_core[target] + noise)[None, :])[0]

    # Build 800-step stream
    stream = []
    # Assign each core fact 4-6 occurrences spaced across the stream
    # Early core (0..39): mostly in steps 0..260 (so by step 800 they have aged!)
    # Mid/late core (40..119): distributed across steps 120..780
    step_events = [[] for _ in range(800)]
    for cid in range(n_core):
        n_occ = int(rng.integers(4, 7))
        if cid < 40:
            steps = np.sort(rng.choice(np.arange(0, 220), size=n_occ, replace=False))
        else:
            steps = np.sort(rng.choice(np.arange(100, 780), size=n_occ, replace=False))
        for st in steps:
            step_events[int(st)].append(("core", cid, X_core[cid], Y_core[cid]))

    # Distribute transient facts uniformly across 800 steps
    trans_steps = rng.integers(0, 800, size=n_transient)
    for tid, st in enumerate(trans_steps):
        step_events[int(st)].append(("trans", 10000 + tid, X_trans[tid], Y_trans[tid]))

    # Distribute near-neighbor confusable facts in steps 220..799 (after early core!)
    conf_steps = rng.integers(220, 800, size=n_confuse)
    for fid, st in enumerate(conf_steps):
        step_events[int(st)].append(("conf", 20000 + fid, X_conf[fid], Y_conf[fid]))

    return {
        "X_pre": X_pre, "Y_pre": Y_pre,
        "X_core": X_core, "Y_core": Y_core,
        "step_events": step_events,
    }


def evaluate_recall(net: DualMemoryNet, X_eval: np.ndarray, Y_eval: np.ndarray,
                    all_Y_pool: np.ndarray, rng: np.random.Generator,
                    use_lora=False, use_sparse=True, ext_buf: EpisodicBuffer = None,
                    query_noise=0.055):
    """
    Evaluate Top-1 factual recall against the full candidate value pool under mild query perturbation.
    """
    Q = normalize_rows(X_eval + rng.normal(0, query_noise, X_eval.shape))
    Y_pred, _ = net.forward(Q, use_lora=use_lora, use_sparse=use_sparse)

    if ext_buf is not None:
        for i in range(len(Q)):
            val, sim = ext_buf.retrieve(Q[i], sim_threshold=0.62)
            if val is not None:
                # Blend or override with external retrieval when confident
                Y_pred[i] = val

    # Check if predicted vector is closest to its true target Y_eval[i] among all_Y_pool
    sims_pred_true = np.sum(normalize_rows(Y_pred) * normalize_rows(Y_eval), axis=1)
    sims_pool = cosine_sim(Y_pred, all_Y_pool)
    max_pool = np.max(sims_pool, axis=1)
    correct = (sims_pred_true >= max_pool - 1e-6) & (sims_pred_true > 0.45)
    return float(np.mean(correct))
