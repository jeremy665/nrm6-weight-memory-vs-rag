# NRM-6: Honest Benchmark - Weight-Based Live Memory vs Plain Vector-RAG

[![SPONSORED BY E2B FOR STARTUPS](https://img.shields.io/badge/SPONSORED%20BY-E2B%20FOR%20STARTUPS-ff3001?style=for-the-badge&labelColor=black)](https://e2b.dev/startups)

Thanks to the E2B for Startups team for helping us test code in isolated sandboxes.

**Can a frozen small language model (`Qwen3-1.7B`) learn live facts into O(1) fixed weights, reject poisoned claims automatically, consolidate via RAM-free sleep (`0` stored traces), and beat standard Vector-RAG?**

We tested `NRM-6` head-to-head against a clean, industry-standard **Plain Vector-RAG (`BAAI/bge-small-en-v1.5` + `Qwen3-1.7B`)** baseline on frozen, SHA-256-locked public benchmarks (**Princeton NLP `MQuAKE-CF-3k`** and **`LongMemEval`**) plus autonomous poison-rejection and continual-override stress tests.

This repo publishes **both where weight-based memory wins AND where plain Vector-RAG still wins** - including a follow-up failure audit that caught an `87-100%` false-recall bug from narrow embedding cones and how mean-centering reduced it to `0.0%`.

![NRM-6 vs Plain Vector-RAG Dashboard](assets/nrm6_dashboard.png)

---

## Locked v2.0 Benchmark Results (`Qwen/Qwen3-1.7B`, Zero Base-Model LoRA)

All models run against the exact same frozen 6-gate suite (`locked_v2.0`). Base `Qwen3-1.7B` weights stay **100% frozen** (zero base-brain forgetting on Gate 6).

| Model | Storage | Max RAM Traces / Raw Bytes | **6-Gate Avg** | G1 MQuAKE (1h / 2h) | G2 LongMemEval | G3 Auto Verifier (Poison Block) | G4 48f RAM-Free (Cross-Ph Override) | G5 3x-Edit (Stale Leak) | G6 Base Brain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NRM-6 Final + WISER Sleep (KeySnap)** | O(1) weights | **0 / 0B** | **78.9%** | **77.5%** (85.0% / 70.0%) | 37.5% | 83.3% (**100.0%**) | 75.0% (**100.0%**) | **100.0%** (**0.0%**) | **100.0%** |
| **Plain Vector-RAG (BGE-small + Qwen3-1.7B)** | O(N) RAM DB | 52 / 80KB | **68.3%** | 20.0% (30.0% / 10.0%) | **68.8%** | 66.7% (0.0%) | **91.7%** (0.0%) | 62.5% (37.5%) | **100.0%** |
| **NRM-6 Final Control (Uniform Eigen-Dream)** | O(1) weights | 0 / 0B | 67.2% | 70.0% (75.0% / 65.0%) | 37.5% | 83.3% (100.0%) | 50.0% (100.0%) | 62.5% (0.0%) | 100.0% |
| **NRM-6 Unverified Control (No Auto Verifier)** | O(1) weights | 0 / 0B | 56.8% | 70.0% (75.0% / 65.0%) | 37.5% | 33.3% (0.0%) | 50.0% (100.0%) | 50.0% (0.0%) | 100.0% |
| **Frozen Qwen3-1.7B (No Memory)** | none | 0 / 0B | 16.7% | 0.0% (0.0% / 0.0%) | 0.0% | 0.0% (100.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 100.0% |

---

## Honest Takeaways: When to Use Weights vs Vector-RAG

### Where Weight-Based Memory (`NRM-6`) Wins Hard
1. **Multi-hop live belief edits (`MQuAKE`):** **`77.5%` vs `20.0%`** (`3.9x` Vector-RAG). Plain RAG retrieves contradictory old and new chunks together and gets confused across 2-hop chains; weight updates cleanly overwrite the entity belief.
2. **Sequential overwrites (`3x-Edit`):** **`100.0%` accuracy with `0.0%` stale leaks** vs Vector-RAG **`62.5%` with `37.5%` stale leaks**.
3. **Autonomous poison rejection (Gate 3):** **`100.0%` poison blocked** via execution/epistemic verifier gating vs **`0.0%`** blocked by unverified Vector-RAG.
4. **Zero raw-text retention after Sleep (Gate 4):** All `48` facts consolidated into fixed O(1) weights with **`0` RAM traces / `0` raw text bytes** left in memory and **`100.0%` cross-phase override** (vs `0.0%` override for Vector-RAG).

### Where Plain Vector-RAG Still Wins (Do Not Replace It Blindly)
1. **Messy verbatim conversational recall (`LongMemEval`):** Plain Vector-RAG beats `NRM-6` **`68.8%` vs `37.5%`**. Storing exact verbatim dialogue turns in a cheap vector index is far better than compressing noisy transcripts into fixed weights.
2. **Practical hybrid split:** Keep **Plain Vector-RAG** for verbatim logs and raw document retrieval; use **verifier-gated weight memory** strictly for structured, mutable beliefs that require fast overrides and poison immunity.

---

## Follow-Up Honesty Audits (Bugs We Caught & Fixed)

1. **Embedding-Cone False Recall (`GOALPOST` audit):** When memory was populated, `BAAI/bge-small-en-v1.5`'s narrow anisotropy cone (`cos = 0.80-0.91` even on unrelated prompts) caused **`87-100%` false memory recall on unrelated general QA** (missed by empty-memory Gate 6). Simple **mean-centering** of query/key embeddings cut false recall to **`0.0%`** and restored **`90.0%`** unrelated QA accuracy.
2. **Ablative Deletion & Distillation Bottleneck (20 disjoint `LongMemEval` dev items):** Deleting the target memory dropped accuracy from `40.0% (8/20)` to `0.0%` (`3.3x` confidence drop) vs deleting a random unrelated memory (`45.0%`), proving recall was causally grounded. Dissecting the 12 failures showed **8/12 failed during fact distillation before write** and **4/12 came from episode cross-talk**.

---

## Repository Contents

- `nrm6_v2_brain.py` - Core O(1) fixed-weight synthetic hippocampus, KeySnap addressing, and RAM-free sleep consolidation module (`Qwen3-1.7B` weights stay frozen).
- `nrm6_v2_corpus.py` - Benchmark corpus loader & synthetic multi-edit / poison-test generators.
- `train_and_eval_nrm6.py` - End-to-end training and 6-gate evaluation script (runs on a single `NVIDIA T4` or `L4` GPU in ~5 minutes).
- `train_and_eval_nrm6_v2.py` - v2 hybrid key-router & sleep evaluation runner.
- `vector_rag_baseline.py` - Fair industry-standard `BAAI/bge-small-en-v1.5` + `Qwen3-1.7B` Vector-RAG baseline.
- `nrm6_dashboard_gen.py` - Reproduces `assets/nrm6_dashboard.png` directly from locked JSON outputs.
- `results/nrm6_final_locked_v2_results.json` & `results/nrm6_champion_locked_v2_results.json` - Raw locked evaluation metrics.

## Quickstart

```bash
pip install torch transformers sentence-transformers matplotlib numpy
python3 train_and_eval_nrm6.py
```

## License

MIT License. Built as independent open ML research by Andrew Adams (`THE SEO AGENT PTY LTD`, Queensland, Australia).
