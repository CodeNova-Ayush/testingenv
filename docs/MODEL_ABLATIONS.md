# DOOM-MIND Model Ablations & Inference Latency Benchmarks

## 1. Batch-Size-1 Single-Thread CPU Inference Benchmark

Measured on local Apple Silicon host (`torch.set_num_threads(1)`, `torch.inference_mode()`, 10 warmup + 200 timed calls per variant):

| Variant | Configuration | Parameters | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A — Feedforward | `use_gru=False, use_episodic=False` | 462,493 | 0.514 | 0.509 | 0.540 | 0.579 |
| B — Multimodal + GRU (Default) | `use_gru=True, use_episodic=False` | 791,453 | 0.547 | 0.542 | 0.572 | 0.654 |
| C — GRU + Episodic Memory (16 slots) | `use_gru=True, use_episodic=True` | 1,120,669 | 0.629 | 0.622 | 0.668 | 0.708 |
| D — Multimodal + GRU + Depth | `use_gru=True, use_depth=True` | 860,878 | 0.789 | 0.780 | 0.861 | 0.900 |
| E — Multimodal + GRU + RGB | `use_gru=True, use_rgb=True` | 861,678 | 0.855 | 0.844 | 0.918 | 0.995 |
| F — Multimodal + GRU + RGB + Depth | `use_gru=True, use_rgb=True, use_depth=True` | 907,806 | 1.151 | 1.109 | 1.307 | 1.857 |

All 6 variants run **20×–75× faster** than the 40 ms competition per-decision compute budget on 1 CPU thread.

## 2. Smoke Training & Validation Summary (`Variant B`, 1,024-Step Smoke Checkpoint)

- **Smoke run (`training.train --trainer auto --total-steps 1024`)**: 8 updates, `161.3` steps/s on CPU, finite losses (`pg_loss=-0.00027`, `v_loss=0.00173`, `entropy=6.15813`, `approx_kl=0.00031`), exported [submission/weights/model.pt](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/submission/weights/model.pt).
- **Held-out val evaluation (6 maps, 1,024-step smoke weights)**: `0.00` exits, `4.67 ± 4.35` unique cells (max 14), `0.078` stuck rate, `0.714 ms` mean / `0.859 ms` P95 latency.
- **Full Colab T4 Multi-Million-Step Ablation Comparisons (A–F + RND Curiosity)**: Pending execution on Google Colab Tesla T4 GPU via [notebooks/DOOM_MIND_TRAINING.ipynb](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/notebooks/DOOM_MIND_TRAINING.ipynb).
