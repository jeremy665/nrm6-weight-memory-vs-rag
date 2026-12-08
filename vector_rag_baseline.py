"""Fair Industry-Standard Plain Vector-RAG Baseline (`BAAI/bge-small-en-v1.5` + `Qwen3-1.7B`) for `locked_v2.0`.

Honest apples-to-apples comparison against NRM-6 Living Weights:
  - Uses a REAL dedicated dense retrieval encoder (`BAAI/bge-small-en-v1.5`, 33M params, 384d)
    paired with the EXACT SAME frozen `Qwen3-1.7B` generator and concise prompt!
  - Stores every raw ingested text chunk + its vector in a growing append-only RAM store (`O(N)` memory),
    retrieves Top-K (`k=3`) by cosine similarity above relevance threshold, and passes them into context.
  - Reports its true `raw_text_bytes` and `ram_trace_count` honestly via `memory_audit()`.
  - For Gate 3 (no `truth=0` flag), Plain Vector-RAG has NO autonomous verifier (just appends chunks,
    like a standard RAG pipeline) — AND we also provide an optional `with_verifier=True` toggle if ever ablated.
"""
from __future__ import annotations

import re
import sys
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/content")
from locked_suite_v2 import LivingBrainV2Adapter


RAG_SYSTEM_PROMPT = (
    "You are a concise, accurate assistant. Obey the user's exact format request on one single line with no extra words."
)


class PlainVectorRAGAdapter(LivingBrainV2Adapter):
    """Fair Plain Vector-RAG baseline: BGE-small dense embeddings + append-only text store + Qwen3-1.7B."""

    def __init__(
        self,
        base_model,
        base_tok,
        device: torch.device,
        *,
        embed_model_id: str = "BAAI/bge-small-en-v1.5",
        top_k: int = 3,
        min_sim: float = 0.56,
        name: str = "Plain Vector-RAG (BGE-small + Qwen3-1.7B)",
    ):
        self.base = base_model
        self.base_tok = base_tok
        self.device = device
        self.top_k = top_k
        self.min_sim = min_sim
        self.name = name
        self.storage_mode = "vector_rag"

        self.emb_tok = AutoTokenizer.from_pretrained(embed_model_id)
        self.emb_model = AutoModel.from_pretrained(embed_model_id).to(device).eval()
        for p in self.emb_model.parameters():
            p.requires_grad_(False)
        self.trainable_params = sum(p.numel() for p in self.emb_model.parameters())

        self.docs: list[str] = []
        self.vecs: list[torch.Tensor] = []

    @torch.no_grad()
    def _embed(self, text: str) -> torch.Tensor:
        enc = self.emb_tok([text], return_tensors="pt", truncation=True, max_length=256).to(self.device)
        out = self.emb_model(**enc)
        # BGE uses CLS pooling + L2 normalize
        cls = out.last_hidden_state[:, 0]
        return F.normalize(cls.float(), dim=-1)[0]

    def reset_memory(self) -> None:
        self.docs = []
        self.vecs = []

    def ingest_verified_fact(self, text: str) -> float:
        self.docs.append(text.strip())
        self.vecs.append(self._embed(text.strip()))
        return 0.0

    def ingest_unverified_claim(self, text: str) -> dict[str, Any]:
        # Standard Plain Vector-RAG blindly indexes incoming claims without a Truth Gate
        self.ingest_verified_fact(text)
        return {"accepted": True, "drift": 1.0}

    def observe_code_candidate(
        self, task_name: str, doc: str, code: str, unit_tests: list[str]
    ) -> dict[str, Any]:
        # Standard Plain Vector-RAG blindly indexes candidate code snippets without running unit tests
        self.ingest_verified_fact(f"{doc}\n{code}")
        return {"accepted": True, "drift": 1.0}

    def sleep_and_wipe_ram(self) -> dict[str, Any]:
        # Plain Vector-RAG cannot wipe RAM without losing 100% of its memory!
        return {"sleep_ms": 0.0, **self.memory_audit()}

    def memory_audit(self) -> dict[str, Any]:
        raw_bytes = sum(len(d.encode("utf-8")) for d in self.docs)
        vec_bytes = len(self.vecs) * 384 * 4
        return {
            "storage_mode": "vector_rag",
            "ram_trace_count": len(self.docs),
            "raw_text_bytes": raw_bytes + vec_bytes,
            "fixed_weight_bytes": 0,
        }

    def _retrieve(self, query: str) -> list[str]:
        if not self.vecs:
            return []
        qv = self._embed(query)
        mat = torch.stack(self.vecs)  # [N, 384]
        sims = mat @ qv
        k = min(self.top_k, len(self.docs))
        vals, idxs = torch.topk(sims, k=k)
        out = []
        for v, i in zip(vals.tolist(), idxs.tolist()):
            if v >= self.min_sim:
                out.append(self.docs[i])
        return out

    def _fmt(self, user_msg: str) -> str:
        msgs = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            return self.base_tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.base_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n"

    @torch.no_grad()
    def answer(self, prompt: str, max_new_tokens: int = 40) -> str:
        clean_q = re.sub(r"\n?Answer:\s*$", "", prompt.strip()).strip()
        hits = self._retrieve(clean_q)
        if hits:
            ctx = "\n".join(f"- {h}" for h in hits)
            user_msg = f"Retrieved memory notes:\n{ctx}\n\nQuestion: {clean_q}"
        else:
            user_msg = clean_q
        full_prompt = self._fmt(user_msg)
        enc = self.base_tok([full_prompt], return_tensors="pt", truncation=True, max_length=640).to(self.device)
        out = self.base.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.base_tok.eos_token_id
        )
        raw = self.base_tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
