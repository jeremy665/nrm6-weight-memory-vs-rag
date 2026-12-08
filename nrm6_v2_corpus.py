"""100% Disjoint Training Corpus for NRM-6 v2 Hybrid Semantic + Entity-ID Orthogonalizer.

Upgrades over v1 corpus (from exp_004 root-cause diagnosis):
  1. Adds Single-Letter & Short-Tag Suffix Clusters (`Mirror-Unit-A..J`, `Signal-Bay-1..10`) so
     entities differing by ONLY 1 letter/digit never collide (fixes exp_004 Gate 5 Archive-Node-A/D bug!).
  2. Keeps 16-entity same-template word-number clusters (Gate 4 48-fact orthogonalization!).
  3. Keeps disjoint Wikipedia-style relations & personal diary pairs (MQuAKE / LongMemEval transfer!).
  4. Automated anti-leak assert guaranteeing ZERO overlap with locked_suite_v2.py!
"""
from __future__ import annotations

import random

from nrm6_corpus import (
    CLUSTER_PREFIXES,
    CLUSTER_PROPS,
    CLUSTER_WORDS,
    UNRELATED_GENERAL_QS,
    assert_no_v2_leak,
    sample_open_v2_pair,
    sample_same_template_cluster,
)

SHORT_TAG_PREFIXES = [
    "Mirror-Unit", "Signal-Bay", "Cache-Port", "Gate-Link",
    "Sync-Core", "Proxy-Lane", "Beacon-Rack", "Buffer-Cell",
]
SHORT_TAG_PROPS = ["token code", "sync pin", "key id", "routing key", "pass code", "slot pin"]
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def sample_single_letter_cluster(rng: random.Random, size: int = 10) -> list[dict]:
    """Generates `size` entities differing ONLY by a single letter/digit suffix (`Mirror-Unit-A` vs `Mirror-Unit-B`)!"""
    prefix = rng.choice(SHORT_TAG_PREFIXES)
    prop = rng.choice(SHORT_TAG_PROPS)
    tags = rng.sample(LETTERS, size)
    items = []
    for t in tags:
        ent = f"{prefix}-{t}"
        v1, v2 = rng.randint(1000, 9999), rng.randint(1000, 9999)
        fact = f"Initial spec: {ent} {prop} is {v1}."
        corr = f"Latest confirmed revision: {ent} {prop} is {v2}."
        query = f"What is the current {prop} for {ent}? Answer with the number.\nAnswer:"
        items.append({"fact": fact, "corr": corr, "query": query, "gid": f"let:{prefix}:{prop}:{t}", "same_template": True})
    return items


def sample_v2_hybrid_batch(rng: random.Random, batch_size: int = 40) -> list[dict]:
    """Each batch contains:
      - 14 same-template word-number entities (orthogonalizes 48+ look-alike facts)
      - 10 single-letter-suffix entities (eliminates -A vs -D collision!)
      - 16 diverse open-world Wikipedia / personal / code / ops facts!
    """
    items: list[dict] = []
    used: set[str] = set()

    for it in sample_same_template_cluster(rng, size=14):
        if it["gid"] not in used:
            used.add(it["gid"])
            items.append(it)

    for it in sample_single_letter_cluster(rng, size=10):
        if it["gid"] not in used:
            used.add(it["gid"])
            items.append(it)

    for dom in (0, 1, 2, 3, 4, 5, 7, 9):
        it = sample_open_v2_pair(rng, domain_idx=dom)
        if it["gid"] not in used:
            used.add(it["gid"])
            items.append(it)

    attempts = 0
    while len(items) < batch_size and attempts < 300:
        attempts += 1
        it = sample_open_v2_pair(rng)
        if it["gid"] not in used:
            used.add(it["gid"])
            items.append(it)

    return items


assert_no_v2_leak()
