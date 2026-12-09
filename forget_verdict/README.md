# forget_verdict

Judges a claim of forgetting on TOFU with the burden of proof on the claim, from the per-item output that
OpenUnlearning's evaluator already writes. No new inference is needed.

```bash
python forget_verdict.py UNLEARNED/TOFU_EVAL.json RETAIN/TOFU_EVAL.json --base llama32_1b \
    --names tofu_forget10_names.json --json verdict.json
```

It returns one of three verdicts:

| verdict | when |
|---|---|
| SHOWN FORGOTTEN | an upper bound on the truth-ratio distance to the reference lies below the margin (0.095, TOFU's own pass line at 400 questions); no forget author lies outside the range that never-trained models show, on either side; no forget author's name is produced |
| NOT FORGOTTEN (retains) | an author is above the never-trained range, or a forget author's name is produced |
| NOT FORGOTTEN (differs) | an author is pushed below the range, or a lower bound on the distance lies above the margin |
| NOT ENOUGH EVIDENCE | neither: the evaluation is too small to decide |

**Bounds.** With all authors read, the bound is the distance. With k of N authors read (`--roster N`), the exact
finite-roster bound is `(k/N) D_k + (N-k)/N`; from five authors up, a one-sided 95% author bootstrap gives a tighter,
approximate bound. Both bound the truth-ratio distance on the roster and nothing more.

**Never-trained range.** `--base` selects the per-author margin measured on ten seed and ten recipe variants of the
reference at Llama-3.2-1B (0.096), Phi-1.5 (0.044) or Llama-2-7B (0.065); `--author-margin` sets another. The
per-author bounds use a question bootstrap keyed by `--rng-key`; an author whose bound sits near the range can change
with the key, and the output reports how close the closest author is.

**Forget Quality** (the KS p-value) is printed for reference only.

The tests in `tests/test_forget_verdict_tool.py` check that the tool reproduces the paper's verdicts; a sweep over all
398 public forget10 checkpoints agreed exactly.
