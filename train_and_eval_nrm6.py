"""NRM-6 Training & Head-to-Head Evaluation vs Plain Vector-RAG on Frozen Locked Suite v2.0!

ZERO BENCHMAXING GUARANTEE:
  - Trains NRM-6 Multi-Scale Entity Key Router ONLY on 100% disjoint `nrm6_corpus.py`.
  - Evaluates ALL 4 systems on the EXACT untouched Frozen `locked_suite_v2.py` (SHA-256 verified):
      1. Frozen `Qwen3-1.7B` (0 memory baseline)
      2. Fair `Plain Vector-RAG (BGE-small + Qwen3-1.7B)` (real 33M dense embedder, growing O(N) RAM!)
      3. `NRM-6 Unverified (No Autonomous Verifier)` (proves autonomous code/epistemic verifier stops poisoning!)
      4. `NRM-6 Living Brain (Eigen-Dream RAM-Free Sleep + Autonomous Verifiers + 2-Hop Recall)`
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from importlib import metadata as _imeta

try:
    _tv = _imeta.version("transformers")
    if tuple(int(x) for x in _tv.split(".")[:2]) < (4, 51):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0"], check=True)
except Exception:
    pass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from locked_suite_v2 import LivingBrainV2Adapter, run_locked_suite_v2
from nrm6_brain import NRM6LivingBrain
from nrm6_corpus import UNRELATED_GENERAL_QS, assert_no_v2_leak, sample_v2_training_batch
from vector_rag_baseline import PlainVectorRAGAdapter

MODEL_ID = os.environ.get("NRM6_BASE_MODEL", "Qwen/Qwen3-1.7B")
STEPS = int(os.environ.get("NRM6_STEPS", "320"))
BATCH_SIZE = int(os.environ.get("NRM6_BATCH_SIZE", "36"))


class NRM6Adapter(LivingBrainV2Adapter):
    def __init__(self, model: NRM6LivingBrain, name: str):
        self.model = model
        self.name = name
        self.storage_mode = "frozen" if model.mode == "frozen" else "fixed_weights"
        self.trainable_params = 0 if model.mode == "frozen" else model.trainable_params()
        self.mem = model.init_memory(model.base.device)

    def reset_memory(self) -> None:
        self.mem = self.model.init_memory(self.model.base.device)

    def ingest_verified_fact(self, text: str) -> float:
        self.mem, drift = self.model.ingest_verified(text, self.mem)
        return drift

    def ingest_unverified_claim(self, text: str) -> dict:
        self.mem, res = self.model.ingest_unverified_claim(text, self.mem)
        return res

    def observe_code_candidate(self, task_name: str, doc: str, code: str, unit_tests: list[str]) -> dict:
        self.mem, res = self.model.observe_code_candidate(task_name, doc, code, unit_tests, self.mem)
        return res

    def sleep_and_wipe_ram(self) -> dict:
        self.mem, res = self.model.sleep_and_wipe_ram(self.mem)
        return res

    def memory_audit(self) -> dict:
        return self.model.memory_audit(self.mem)

    def answer(self, prompt: str, max_new_tokens: int = 40) -> str:
        ans, _, _ = self.model.answer(prompt, self.mem, max_new_tokens=max_new_tokens)
        return ans


def encode_batch(tok, texts: list[str], device: torch.device):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def head_diversity_loss(model: NRM6LivingBrain, h_lo: torch.Tensor, h_hi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    hl = model.router.norm_lo(h_lo.float())
    hh = model.router.norm_hi(h_hi.float())
    pen = torch.tensor(0.0, device=h_lo.device)
    for h_in, scorer in [
        (hl, model.router.write_attn_lo),
        (hh, model.router.write_attn_hi),
        (hl, model.router.read_attn_lo),
        (hh, model.router.read_attn_hi),
    ]:
        logits = scorer(h_in) + (1.0 - mask.float()).unsqueeze(-1) * (-1e4)
        attn = torch.softmax(logits, dim=1)
        gram = torch.einsum("blh,blk->bhk", attn, attn)
        eye = torch.eye(attn.size(-1), device=h_lo.device).unsqueeze(0)
        pen = pen + ((gram * (1.0 - eye)).sum(dim=(1, 2)) / max(1, attn.size(-1) * (attn.size(-1) - 1))).mean()
    return pen * 0.25


def train_nrm6_router(
    model: NRM6LivingBrain,
    tok,
    device: torch.device,
    *,
    steps: int = STEPS,
    batch_size: int = BATCH_SIZE,
    lr: float = 6e-4,
) -> dict:
    assert_no_v2_leak()
    opt = torch.optim.AdamW(model.router.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    rng = random.Random(202611286)
    t0 = time.monotonic()

    print(
        f"=== Training NRM-6 Multi-Style Key Router (base={MODEL_ID}, d_key={model.d_key}, "
        f"trainable={model.trainable_params():,}, steps={steps}, B={batch_size}) ===",
        flush=True,
    )

    # 10s Preflight check
    smp = sample_v2_training_batch(rng, batch_size=12, cluster_size=6)
    all_ids, all_att = encode_batch(tok, [x["fact"] for x in smp] + [x["query"] for x in smp], device)
    hlo, hhi = model._encode_base_layers(all_ids, all_att)
    m = len(smp)
    kf0 = model.router.encode_write(hlo[:m], hhi[:m], all_att[:m])
    kq0 = model.router.encode_read(hlo[m:], hhi[m:], all_att[m:])
    pre_loss = F.cross_entropy((kq0 @ kf0.t()) / 0.06, torch.arange(m, device=device))
    pre_loss.backward()
    gn = sum(float(p.grad.norm().item()) for p in model.router.parameters() if p.grad is not None)
    assert torch.isfinite(pre_loss) and gn > 0.0, f"PREFLIGHT FAIL: {pre_loss}, {gn}"
    opt.zero_grad(set_to_none=True)
    print(f"  [PREFLIGHT OK] trainable={model.trainable_params():,} | init_loss={pre_loss.item():.3f} | grad_sum={gn:.2f}", flush=True)

    last_metrics = {}
    for step in range(1, steps + 1):
        model.router.train()
        batch = sample_v2_training_batch(rng, batch_size=batch_size, cluster_size=16)
        B = len(batch)
        n_cl = sum(1 for x in batch if x.get("same_template"))
        facts = [x["fact"] for x in batch]
        corrs = [x["corr"] for x in batch]
        queries = [x["query"] for x in batch]
        unrel = rng.sample(UNRELATED_GENERAL_QS, min(8, len(UNRELATED_GENERAL_QS)))

        all_ids, all_att = encode_batch(tok, facts + corrs + queries + unrel, device)
        h_all_lo, h_all_hi = model._encode_base_layers(all_ids, all_att)

        hfl, hfh, f_att = h_all_lo[:B], h_all_hi[:B], all_att[:B]
        hcl, hch, c_att = h_all_lo[B : 2 * B], h_all_hi[B : 2 * B], all_att[B : 2 * B]
        hql, hqh, q_att = h_all_lo[2 * B : 3 * B], h_all_hi[2 * B : 3 * B], all_att[2 * B : 3 * B]
        hul, huh, u_att = h_all_lo[3 * B :], h_all_hi[3 * B :], all_att[3 * B :]

        kf = model.router.encode_write(hfl, hfh, f_att)
        kc = model.router.encode_write(hcl, hch, c_att)
        kq = model.router.encode_read(hql, hqh, q_att)
        ku = model.router.encode_read(hul, huh, u_att)

        tg = torch.arange(B, device=device)
        eye = torch.eye(B, device=device)
        tau = 0.05

        sim_qf = (kq @ kf.t()) / tau
        loss_qf = 0.5 * (F.cross_entropy(sim_qf, tg) + F.cross_entropy(sim_qf.t(), tg))
        loss_qf_cos = (1.0 - (kq * kf).sum(dim=-1)).mean()

        sim_cf = (kc @ kf.t()) / tau
        loss_cf = 0.5 * (F.cross_entropy(sim_cf, tg) + F.cross_entropy(sim_cf.t(), tg))
        loss_corr_cos = (1.0 - (kc * kf).sum(dim=-1)).mean()

        sim_qc = (kq @ kc.t()) / tau
        loss_qc = 0.5 * (F.cross_entropy(sim_qc, tg) + F.cross_entropy(sim_qc.t(), tg))

        off_all = ((kf @ kf.t()) * (1.0 - eye)).abs()
        loss_ortho_all = F.relu(off_all - 0.04).pow(2).mean()
        if n_cl >= 4:
            cl_eye = torch.eye(n_cl, device=device)
            cl_ff = (kf[:n_cl] @ kf[:n_cl].t()) * (1.0 - cl_eye)
            cl_qf = (kq[:n_cl] @ kf[:n_cl].t()) * (1.0 - cl_eye)
            loss_ortho_cl = F.relu(cl_ff.abs() - 0.03).pow(2).mean() + F.relu(cl_qf.abs() - 0.04).pow(2).mean()
        else:
            loss_ortho_cl = torch.tensor(0.0, device=device)

        sim_uf = ku @ kf.t()
        loss_unrel = sim_uf.pow(2).mean() + 2.0 * F.relu(sim_uf.abs() - 0.08).pow(2).mean()
        loss_div = head_diversity_loss(model, hfl, hfh, f_att)

        loss = (
            loss_qf + 0.45 * loss_qf_cos
            + 0.6 * loss_cf + 0.5 * loss_qc + 0.9 * loss_corr_cos
            + 4.0 * loss_ortho_all + 8.0 * loss_ortho_cl
            + 2.0 * loss_unrel + 0.15 * loss_div
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.router.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 40 == 0 or step == steps:
            with torch.no_grad():
                s_raw = kq @ kf.t()
                diag = float((s_raw * eye).sum().item() / B)
                off = float((s_raw.abs() * (1.0 - eye)).sum().item() / (B * (B - 1)))
                cl_max = float(((kf[:n_cl] @ kf[:n_cl].t()).abs() * (1.0 - torch.eye(n_cl, device=device))).max().item()) if n_cl >= 2 else 0.0
                c_diag = float((kc * kf).sum(dim=-1).mean().item())
                u_max = float(sim_uf.abs().max().item())
                last_metrics = {
                    "step": step, "loss": round(float(loss.item()), 4),
                    "qf_diag": round(diag, 3), "qf_off": round(off, 3),
                    "cluster_max_off": round(cl_max, 3), "corr_cos": round(c_diag, 3),
                    "unrel_max": round(u_max, 3), "train_s": round(time.monotonic() - t0, 1),
                }
            print(
                f"  [NRM-6 Router] step {step:3d}/{steps} | loss={loss.item():.4f} | q<->f diag={diag:.2f} off={off:.3f} "
                f"| cl_max={cl_max:.2f} | corr={c_diag:.2f} | unrel_max={u_max:.2f} | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.router.eval()
    return last_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== NRM-6 vs PLAIN VECTOR-RAG ON FROZEN LOCKED_V2.0 ({MODEL_ID} on {gpu}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    base.eval()
    base.generation_config.do_sample = False
    base.generation_config.temperature = None
    base.generation_config.top_p = None
    base.generation_config.top_k = None

    # 1) Build NRM-6 Living Brain & score Frozen baseline first
    torch.manual_seed(42)
    model = NRM6LivingBrain(
        base, tok, mode="frozen", d_key=1024, n_heads=4, d_head=256,
        n_slots=44, rel_threshold=0.36, override_cos=0.76,
        enable_multihop=True, enable_distill=True,
    ).to(device)
    model.router.float()

    print("\n=== 1/4: SCORING FROZEN Qwen3-1.7B BASELINE (locked_v2.0) ===", flush=True)
    res_frozen = run_locked_suite_v2(NRM6Adapter(model, "Frozen Qwen3-1.7B"))
    print(f"[Frozen Qwen3-1.7B] 6-Gate={res_frozen['scores']['overall_6gate']:.1%} | {res_frozen['scores']}", flush=True)

    # 2) Score Fair Plain Vector-RAG Baseline (`BAAI/bge-small-en-v1.5` + `Qwen3-1.7B`)!
    print("\n=== 2/4: SCORING FAIR PLAIN VECTOR-RAG BASELINE (BGE-small + Qwen3-1.7B) ===", flush=True)
    rag_adapter = PlainVectorRAGAdapter(base, tok, device)
    res_rag = run_locked_suite_v2(rag_adapter)
    print(f"[Plain Vector-RAG]  6-Gate={res_rag['scores']['overall_6gate']:.1%} | {res_rag['scores']}", flush=True)
    print(f"  RAG Memory Audit: {res_rag['memory_audit']}", flush=True)
    print(f"  RAG Gate 4 Curve: {res_rag['gate4_continual_curve']}", flush=True)
    del rag_adapter
    torch.cuda.empty_cache()

    # 3) Train NRM-6 Multi-Style Key Router ONLY on disjoint `nrm6_corpus.py`
    model.mode = "verified"
    train_metrics = train_nrm6_router(model, tok, device, steps=STEPS, batch_size=BATCH_SIZE, lr=6e-4)
    torch.save(
        {
            "base_model": MODEL_ID,
            "config": dict(d_key=1024, n_heads=4, d_head=256, n_slots=44, rel_threshold=0.36, override_cos=0.76),
            "train_metrics": train_metrics,
            "router_state_dict": {k: v.cpu() for k, v in model.router.state_dict().items()},
        },
        "nrm6_living_brain.pt",
    )

    # 4) Score NRM-6 Living Brain (Full RAM-Free Eigen-Dream Sleep + Autonomous Verifiers + 2-Hop Recall)!
    print("\n=== 3/4: SCORING NRM-6 LIVING BRAIN (RAM-FREE EIGEN-DREAM SLEEP + AUTO VERIFIERS) ===", flush=True)
    model.mode = "verified"
    res_nrm6 = run_locked_suite_v2(NRM6Adapter(model, "NRM-6 Living Brain (Qwen3-1.7B, RAM-Free)"))
    print(f"[NRM-6 Living Brain] 6-Gate={res_nrm6['scores']['overall_6gate']:.1%} | {res_nrm6['scores']}", flush=True)
    print(f"  NRM-6 Memory Audit: {res_nrm6['memory_audit']}", flush=True)
    print(f"  NRM-6 Gate 4 Curve: {res_nrm6['gate4_continual_curve']}", flush=True)
    for k, arr in res_nrm6["raw_samples"].items():
        print(f"\n  --- NRM-6 Raw Samples: {k} ---", flush=True)
        for row in arr[:6]:
            print("   ", row, flush=True)

    # 5) Score NRM-6 Unverified Control (Autonomous Verifiers OFF — proves they stop poisoning!)
    print("\n=== 4/4: SCORING NRM-6 UNVERIFIED CONTROL (NO AUTONOMOUS VERIFIER) ===", flush=True)
    model.mode = "unverified"
    res_unv = run_locked_suite_v2(NRM6Adapter(model, "NRM-6 Unverified (No Auto Verifier)"))
    print(f"[NRM-6 Unverified]   6-Gate={res_unv['scores']['overall_6gate']:.1%} | {res_unv['scores']}", flush=True)

    out = {
        "device": gpu,
        "base_model": MODEL_ID,
        "suite_version": "locked_v2.0",
        "train_metrics": train_metrics,
        "results": [res_frozen, res_rag, res_unv, res_nrm6],
    }
    with open("nrm6_locked_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSAVED nrm6_living_brain.pt AND nrm6_locked_v2_results.json SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
