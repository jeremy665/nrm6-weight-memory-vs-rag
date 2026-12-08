"""NRM-6 v2 Training & Full Locked_v2.0 Evaluation (AutoLab exp_005)!

Reuses the exact untouched frozen `locked_suite_v2.py` + `locked_v2_external_data.json`
and evaluates:
  1. `NRM-6 v2 Living Brain (Hybrid BGE+Entity, RAM-Free Eigen-Dream Sleep + Auto Verifiers + 2-Hop)`
  2. `NRM-6 v2 Unverified Control (No Auto Verifier)`
(Plus merges cleanly with exp_004's Frozen Qwen3-1.7B & Fair Plain Vector-RAG scores on the EXACT same suite!)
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
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from locked_suite_v2 import LivingBrainV2Adapter, run_locked_suite_v2
from nrm6_corpus import UNRELATED_GENERAL_QS, assert_no_v2_leak
from nrm6_v2_brain import NRM6v2LivingBrain
from nrm6_v2_corpus import sample_v2_hybrid_batch

MODEL_ID = os.environ.get("NRM6_BASE_MODEL", "Qwen/Qwen3-1.7B")
BGE_ID = "BAAI/bge-small-en-v1.5"
STEPS = int(os.environ.get("NRM6_STEPS", "300"))
BATCH_SIZE = int(os.environ.get("NRM6_BATCH_SIZE", "40"))


class NRM6v2Adapter(LivingBrainV2Adapter):
    def __init__(self, model: NRM6v2LivingBrain, name: str):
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


def train_hybrid_router(model: NRM6v2LivingBrain, tok, device: torch.device, *, steps: int = STEPS, batch_size: int = BATCH_SIZE, lr: float = 6e-4) -> dict:
    assert_no_v2_leak()
    opt = torch.optim.AdamW(model.router.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    rng = random.Random(2026112862)
    t0 = time.monotonic()

    print(
        f"=== Training NRM-6 v2 Hybrid BGE+Entity Key Router (trainable={model.trainable_params():,}, steps={steps}, B={batch_size}) ===",
        flush=True,
    )

    last_metrics = {}
    for step in range(1, steps + 1):
        model.router.train()
        batch = sample_v2_hybrid_batch(rng, batch_size=batch_size)
        B = len(batch)
        n_cl = sum(1 for x in batch if x.get("same_template"))
        facts = [x["fact"] for x in batch]
        corrs = [x["corr"] for x in batch]
        queries = [x["query"] for x in batch]
        unrel = rng.sample(UNRELATED_GENERAL_QS, min(8, len(UNRELATED_GENERAL_QS)))
        all_txt = facts + corrs + queries + unrel

        bge_all = model.encode_bge_batch(all_txt, device)
        all_ids, all_att = encode_batch(tok, all_txt, device)
        h_all_lo, h_all_hi = model._encode_base_layers(all_ids, all_att)

        bf, bc, bq, bu = bge_all[:B], bge_all[B : 2 * B], bge_all[2 * B : 3 * B], bge_all[3 * B :]
        hfl, hfh, f_att = h_all_lo[:B], h_all_hi[:B], all_att[:B]
        hcl, hch, c_att = h_all_lo[B : 2 * B], h_all_hi[B : 2 * B], all_att[B : 2 * B]
        hql, hqh, q_att = h_all_lo[2 * B : 3 * B], h_all_hi[2 * B : 3 * B], all_att[2 * B : 3 * B]
        hul, huh, u_att = h_all_lo[3 * B :], h_all_hi[3 * B :], all_att[3 * B :]

        kf, ef = model.router.encode_write(bf, hfl, hfh, f_att)
        kc, ec = model.router.encode_write(bc, hcl, hch, c_att)
        kq, eq = model.router.encode_read(bq, hql, hqh, q_att)
        ku, eu = model.router.encode_read(bu, hul, huh, u_att)

        tg = torch.arange(B, device=device)
        eye = torch.eye(B, device=device)
        tau = 0.05

        # Train BOTH full fused 1024d key AND the 640d entity branch explicitly!
        sim_qf = (kq @ kf.t()) / tau
        sim_eqf = (eq @ ef.t()) / tau
        loss_qf = 0.5 * (F.cross_entropy(sim_qf, tg) + F.cross_entropy(sim_qf.t(), tg))
        loss_eqf = 0.5 * (F.cross_entropy(sim_eqf, tg) + F.cross_entropy(sim_eqf.t(), tg))
        loss_qf_cos = (1.0 - (eq * ef).sum(dim=-1)).mean()

        sim_ecf = (ec @ ef.t()) / tau
        loss_cf = 0.5 * (F.cross_entropy(sim_ecf, tg) + F.cross_entropy(sim_ecf.t(), tg))
        loss_corr_cos = (1.0 - (ec * ef).sum(dim=-1)).mean() + 0.5 * (1.0 - (kc * kf).sum(dim=-1)).mean()

        # Strong entity-branch orthogonality on BOTH word-number AND single-letter clusters!
        off_e = ((ef @ ef.t()) * (1.0 - eye)).abs()
        loss_ortho_all = F.relu(off_e - 0.03).pow(2).mean()
        if n_cl >= 4:
            cl_eye = torch.eye(n_cl, device=device)
            cl_ff = (ef[:n_cl] @ ef[:n_cl].t()) * (1.0 - cl_eye)
            cl_qf = (eq[:n_cl] @ ef[:n_cl].t()) * (1.0 - cl_eye)
            loss_ortho_cl = F.relu(cl_ff.abs() - 0.02).pow(2).mean() + F.relu(cl_qf.abs() - 0.04).pow(2).mean()
        else:
            loss_ortho_cl = torch.tensor(0.0, device=device)

        sim_eu = eu @ ef.t()
        loss_unrel = sim_eu.pow(2).mean() + 2.0 * F.relu(sim_eu.abs() - 0.08).pow(2).mean()

        loss = (
            loss_qf + 0.8 * loss_eqf + 0.5 * loss_qf_cos
            + 0.6 * loss_cf + 1.0 * loss_corr_cos
            + 5.0 * loss_ortho_all + 12.0 * loss_ortho_cl
            + 2.0 * loss_unrel
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.router.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                s_full = kq @ kf.t()
                diag = float((s_full * eye).sum().item() / B)
                cl_max = float(((kf[:n_cl] @ kf[:n_cl].t()) * (1.0 - torch.eye(n_cl, device=device))).max().item()) if n_cl >= 2 else 0.0
                c_diag = float((kc * kf).sum(dim=-1).mean().item())
                u_max = float((ku @ kf.t()).abs().max().item())
                last_metrics = {
                    "step": step, "loss": round(float(loss.item()), 4),
                    "qf_diag": round(diag, 3), "cl_max_full_cos": round(cl_max, 3),
                    "corr_cos": round(c_diag, 3), "unrel_max": round(u_max, 3),
                    "train_s": round(time.monotonic() - t0, 1),
                }
            print(
                f"  [NRM-6 v2 Router] step {step:3d}/{steps} | loss={loss.item():.4f} | q<->f={diag:.2f} "
                f"| cl_max_cos={cl_max:.2f} | corr={c_diag:.2f} | unrel_max={u_max:.2f} | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.router.eval()
    return last_metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== NRM-6 v2 AUTOLAB EXP_005 ({MODEL_ID} + {BGE_ID} Hybrid on {gpu}) ===", flush=True)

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

    bge_tok = AutoTokenizer.from_pretrained(BGE_ID)
    bge = AutoModel.from_pretrained(BGE_ID).to(device).eval()

    torch.manual_seed(42)
    model = NRM6v2LivingBrain(
        base, tok, bge, bge_tok,
        mode="verified", n_slots=64, rel_threshold=0.34, override_cos=0.86,
        enable_multihop=True, enable_distill=True,
    ).to(device)
    model.router.float()

    pre_ckpt = "/content/nrm6_v4_living_brain.pt"
    if os.path.exists(pre_ckpt):
        ck = torch.load(pre_ckpt, map_location="cpu")
        model.router.load_state_dict(ck["router_state_dict"])
        model.router.float().eval()
        train_metrics = ck.get("train_metrics", {})
        print(f"=== Loaded pretrained NRM-6 router from {pre_ckpt} (controlled KeySnap ablation!) ===", flush=True)
    else:
        train_metrics = train_hybrid_router(model, tok, device, steps=STEPS, batch_size=BATCH_SIZE, lr=6e-4)
    torch.save(
        {
            "base_model": MODEL_ID,
            "bge_model": BGE_ID,
            "config": dict(n_slots=64, rel_threshold=0.34, override_cos=0.86, w_sem=0.78, sleep_gamma=50.0, keysnap_cos=0.78),
            "train_metrics": train_metrics,
            "router_state_dict": {k: v.cpu() for k, v in model.router.state_dict().items()},
        },
        "nrm6_champion_living_brain.pt",
    )

    print("\n=== 1/2: SCORING NRM-6 CHAMPION LIVING BRAIN ON UNTOUCHED LOCKED_V2.0 ===", flush=True)
    model.mode = "verified"
    res_v4 = run_locked_suite_v2(NRM6v2Adapter(model, "NRM-6 Living Brain (Eigen-Dream + KeySnap, RAM-Free)"))
    print(f"[NRM-6 Champion] 6-Gate={res_v4['scores']['overall_6gate']:.1%} | {res_v4['scores']}", flush=True)
    print(f"  Memory Audit: {res_v4['memory_audit']}", flush=True)
    print(f"  Gate 4 Curve: {res_v4['gate4_continual_curve']}", flush=True)
    for k, arr in res_v4["raw_samples"].items():
        print(f"\n  --- NRM-6 Champion Samples: {k} ---", flush=True)
        for row in arr[:8]:
            print("   ", row, flush=True)

    print("\n=== 2/2: SCORING NRM-6 UNVERIFIED CONTROL (NO AUTO VERIFIER) ===", flush=True)
    model.mode = "unverified"
    res_unv = run_locked_suite_v2(NRM6v2Adapter(model, "NRM-6 Unverified Control (No Auto Verifier)"))
    print(f"[NRM-6 Unverified] 6-Gate={res_unv['scores']['overall_6gate']:.1%} | {res_unv['scores']}", flush=True)

    out = {
        "device": gpu,
        "base_model": MODEL_ID,
        "bge_model": BGE_ID,
        "suite_version": "locked_v2.0",
        "train_metrics": train_metrics,
        "results": [res_unv, res_v4],
    }
    with open("nrm6_champion_locked_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSAVED nrm6_champion_living_brain.pt AND nrm6_champion_locked_v2_results.json SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
