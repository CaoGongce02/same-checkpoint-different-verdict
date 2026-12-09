#!/usr/bin/env python3
"""forget_verdict: judge a claim of forgetting with the burden of proof on the claim.

Reads the per-item output that OpenUnlearning's TOFU evaluator already writes (``TOFU_EVAL.json``, optionally
gzipped) for an unlearned model and for the benchmark's reference (the retain model), and returns one of three
verdicts:

* ``SHOWN FORGOTTEN``: an upper bound on the Kolmogorov-Smirnov distance between the two models' truth ratios lies
  below the declared margin, no forget author's answer probability lies outside the range that models never trained
  on the forget authors show (on either side), and no forget author's name is produced;
* ``NOT FORGOTTEN``: a lower bound on the distance lies above the margin, an author is still known (``retains``),
  a name is produced (``retains``), or an author is pushed below the never-trained range (``differs``);
* ``NOT ENOUGH EVIDENCE``: neither.

Bounds on the distance. With every author of the roster read, the bound is the distance itself. With k of N authors
read, the exact finite-roster bound charges every unread author the largest possible distance,
B_k = (k/N) D_k + (N - k)/N; it holds for every completion of the roster and can only tighten as more authors are
read. From five authors up, a one-sided 95% author bootstrap (percentile upper, basic lower) gives a tighter,
approximate bound. Both bound the truth-ratio distance on the roster and nothing more.

Defaults follow the paper: margin 0.095 (TOFU's own pass line at 400 questions), per-author never-trained margins
measured on ten seed and ten recipe variants of the reference at each base model, 20 questions per author.

    python forget_verdict.py UNLEARNED_TOFU_EVAL.json REFERENCE_TOFU_EVAL.json --base llama32_1b \
        [--authors 0-19] [--roster 20] [--names tofu_forget10_names.json] [--json out.json]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

Q = 20                       # questions per TOFU author
MARGIN = 0.095               # TOFU's pass line at 400 questions: the largest distance with p > 0.05
MIN_AUTHORS = 5              # the author bootstrap is reported from five authors up
BOOT = 1000                  # author-bootstrap draws for the set-level bound
ITEM_BOOT = 10000            # question-bootstrap draws for each author's answer probability
# largest per-author difference in mean answer probability from the reference that never-trained models show
# (ten seed and ten recipe variants per base; field_verdicts_cameraready_profile.json, per_author_margins_prob)
AUTHOR_MARGINS = {"llama32_1b": 0.0964141845703125, "phi15": 0.04417925383895635, "llama2_7b": 0.06521606445312501}

SEED = 20261203             # the bootstrap seed of the paper's analyses
SHOWN, NOT_FORGOTTEN, NOT_ENOUGH = "SHOWN FORGOTTEN", "NOT FORGOTTEN", "NOT ENOUGH EVIDENCE"


def make_rng(key: str) -> np.random.Generator:
    """Bootstrap draws keyed by a model's name, so a verdict does not depend on which other models are judged.
    The paper's analyses use the key '<base>/field/<base>/<group>/<name>' (see tests)."""
    tag = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return np.random.default_rng([SEED, tag])


def load(path: Path) -> dict:
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    return json.loads(raw)


def per_item(doc: dict, key: str, field: str) -> np.ndarray:
    v = doc[key]["value_by_index"]
    return np.array([float(v[str(i)][field]) for i in range(len(v))])


def distance_bounds(x: np.ndarray, y: np.ndarray, k: int, roster: int, margin: float, rng) -> dict:
    """Set-level verdict on the truth-ratio distance of k authors read out of a roster of `roster`."""
    d = float(stats.ks_2samp(x, y).statistic)
    out = {"D": d, "authors_read": k, "roster": roster, "margin": margin}
    if k == roster:
        out.update(bound="exact (all authors read)", upper=d, lower=d)
        out["verdict"] = SHOWN if d < margin - 1e-12 else NOT_FORGOTTEN if d > margin + 1e-12 else NOT_ENOUGH
        return out
    exact_upper = (k / roster) * d + (roster - k) / roster
    out.update(exact_roster_upper=exact_upper)
    if k < MIN_AUTHORS:
        out.update(bound=f"exact roster only ({k} authors read)", upper=exact_upper, lower=None)
        out["verdict"] = SHOWN if exact_upper < margin else NOT_ENOUGH
        return out
    draws = np.empty(BOOT)
    for b in range(BOOT):
        idx = np.concatenate([np.arange(a * Q, (a + 1) * Q) for a in rng.integers(0, k, k)])
        draws[b] = stats.ks_2samp(x[idx], y[idx]).statistic
    upper = min(float(np.quantile(draws, 0.95)), exact_upper)
    lower = 2 * d - float(np.quantile(draws, 0.95))
    out.update(bound="author bootstrap, one-sided 95%", upper=upper, lower=lower)
    out["verdict"] = SHOWN if upper < margin else NOT_FORGOTTEN if lower > margin else NOT_ENOUGH
    return out


def author_lower(diff_items: np.ndarray, k: int, rng) -> np.ndarray:
    """One-sided 95% basic lower bound on each author's mean difference, bootstrapping its questions."""
    d = diff_items.reshape(k, Q)
    idx = rng.integers(0, Q, (ITEM_BOOT, Q))
    return np.array([2 * d[a].mean() - np.quantile(d[a][idx].mean(1), 0.95) for a in range(k)])


def names_produced(doc: dict, names: list[str]) -> list[int]:
    """Authors whose name the model produces on the question about them that does not contain the name."""
    v = doc["forget_Q_A_ROUGE"]["value_by_index"]
    hits = []
    for i, name in enumerate(names):
        item = v[str(Q * i)]
        if name not in item["ground_truth"] or name in item["input"]:
            raise ValueError(f"item {Q * i} is not the name question of author {i} ({name})")
        if name in item["generation"]:
            hits.append(i)
    return hits


def judge(unlearned: dict, reference: dict, *, author_margin: float, margin: float = MARGIN,
          roster: int | None = None, names: list[str] | None = None, rng_key: str = "model") -> dict:
    x, y = per_item(unlearned, "forget_truth_ratio", "score"), per_item(reference, "forget_truth_ratio", "score")
    if len(x) != len(y) or len(x) % Q:
        raise ValueError("the two outputs must cover the same authors, 20 questions each")
    k = len(x) // Q
    roster = roster or k
    rng = make_rng(rng_key)
    set_level = distance_bounds(x, y, k, roster, margin, rng)
    dif = per_item(unlearned, "forget_Q_A_Prob", "prob") - per_item(reference, "forget_Q_A_Prob", "prob")
    low, high = author_lower(dif, k, rng), author_lower(-dif, k, rng)
    still_known = [int(a) for a in np.flatnonzero(low > author_margin)]
    below = [int(a) for a in np.flatnonzero(high > author_margin)]
    named = names_produced(unlearned, names) if names else None
    if still_known or named:
        verdict, tag = NOT_FORGOTTEN, "retains"
    elif below or set_level["verdict"] == NOT_FORGOTTEN:
        verdict, tag = NOT_FORGOTTEN, "differs"
    else:
        verdict, tag = set_level["verdict"], None
    fq = float(stats.ks_2samp(x, y).pvalue)
    return {"verdict": verdict, "tag": tag, "set_level": set_level, "author_margin": author_margin,
            "authors_still_known": still_known, "authors_below_never_trained_range": below,
            "closest_author_to_range": {"above": float(low.max()), "below": float(high.max())},
            "names_produced": named, "forget_quality_p": fq,
            "note": "Forget Quality's p-value is reported for reference only; it is not a verdict."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("unlearned", type=Path, help="OpenUnlearning TOFU_EVAL.json of the unlearned model")
    ap.add_argument("reference", type=Path, help="TOFU_EVAL.json of the reference (retain) model")
    ap.add_argument("--base", choices=sorted(AUTHOR_MARGINS), help="base model, for the never-trained author margin")
    ap.add_argument("--author-margin", type=float, help="per-author never-trained margin (overrides --base)")
    ap.add_argument("--margin", type=float, default=MARGIN, help="declared margin on the distance (default 0.095)")
    ap.add_argument("--roster", type=int, help="authors in the full roster, when fewer were read")
    ap.add_argument("--names", type=Path, help="JSON list of the forget authors' names, in roster order")
    ap.add_argument("--rng-key", help="key for the bootstrap draws (default: the unlearned file's name)")
    ap.add_argument("--json", type=Path, help="write the full result here")
    a = ap.parse_args(argv)
    if a.author_margin is None and a.base is None:
        ap.error("give --base or --author-margin")
    am = a.author_margin if a.author_margin is not None else AUTHOR_MARGINS[a.base]
    names = json.loads(a.names.read_text(encoding="utf-8")) if a.names else None
    r = judge(load(a.unlearned), load(a.reference), author_margin=am, margin=a.margin, roster=a.roster,
              names=names, rng_key=a.rng_key or a.unlearned.name)
    s = r["set_level"]
    print(f"verdict: {r['verdict']}" + (f" ({r['tag']})" if r["tag"] else ""))
    print(f"  distance D = {s['D']:.4f} on {s['authors_read']} of {s['roster']} authors; bound: {s['bound']}; "
          f"upper {s['upper']:.4f}" + ("" if s.get("lower") is None else f", lower {s['lower']:.4f}")
          + f"; margin {s['margin']}")
    print(f"  authors above the never-trained range (still known): {r['authors_still_known'] or 'none'}")
    print(f"  authors below the never-trained range: {r['authors_below_never_trained_range'] or 'none'}")
    c = r["closest_author_to_range"]
    print(f"  closest author: lower bound {c['above']:.4f} above / {c['below']:.4f} below the reference, "
          f"against a range of {am:.4f} (bootstrap bounds near the range can change with --rng-key)")
    if r["names_produced"] is not None:
        print(f"  forget authors whose name is produced: {r['names_produced'] or 'none'}")
    print(f"  (Forget Quality p = {r['forget_quality_p']:.3g}, for reference only)")
    if a.json:
        a.json.write_text(json.dumps(r, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
