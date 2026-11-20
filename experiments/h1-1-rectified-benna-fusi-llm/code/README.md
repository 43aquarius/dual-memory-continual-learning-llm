# H1.1 GPU Experiment Kit: Rectified Asymmetric Benna-Fusi + Key-Aligned Sparse Memory Layer

Single-GPU PyTorch / HuggingFace implementation of pre-registered sub-hypothesis **H1.1**, combining:
- **Rectified Asymmetric Benna-Fusi Consolidation Gate** (`rectified_benna_fusi.py`): Forward-only consolidation (`flow = c * max(0, u_fast - u_slow)`) with fast synaptic saturation (`u_fast_cap`) to eliminate the reverse consolidation leak of symmetric diffusive coupling ([Memini, arXiv:2605.05097](https://arxiv.org/abs/2605.05097)).
- **Key-Aligned Sparse Key-Value Memory Layer** (`sparse_memory_layer.py`): Injectable residual sparse memory layer with TF-IDF background pretraining protection ([Sparse Memory Finetuning, arXiv:2510.15103](https://arxiv.org/abs/2510.15103)) and lowest-usage key-aligned slot allocation during asynchronous sleep consolidation.

## Hardware Requirements
- **Qwen2.5-3B (`bf16`)**: 1× 24 GB GPU (RTX 4090 / A10G / L4)
- **Llama-3.1-8B (`bf16`)**: 1× 40–80 GB GPU (A100 / H100)

## Quickstart (3 Commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify consolidation gate unit test (CPU, <1s)
python rectified_benna_fusi.py

# 3. Run all 4 pre-registered arms on a single GPU
for METHOD in seq_lora sparse_ft sym_bf_sparse h1_1_rectified_bf; do
  python train_h1_1_llm.py \
    --model_name Qwen/Qwen2.5-3B \
    --method $METHOD \
    --seed 42 \
    --output_dir ./results_h1_1
done
```

## Files Included
- `protocol.md` — Locked pre-registered GPU experiment protocol and falsification criteria.
- `rectified_benna_fusi.py` — Standalone Rectified Asymmetric Benna-Fusi episodic buffer + built-in self-test.
- `sparse_memory_layer.py` — PyTorch injectable `SparseKeyValueMemoryLayer` with TF-IDF calibration and key-aligned slot allocation.
- `train_h1_1_llm.py` — End-to-end streaming TriviaQA (with bursty distractors) + NaturalQuestions retention runner.
- `requirements.txt` — Minimal PyTorch / HuggingFace dependencies.
