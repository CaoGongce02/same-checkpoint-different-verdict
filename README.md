# Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

Code and data for the AAAI-27 paper of the same title.
Paper (extended version with appendices): [arXiv:2612.14433](https://arxiv.org/abs/2612.14433).

Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to
tell it apart from a model that never saw the data. The verdict depends on how much of the model's output the test
reads: TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost
any two are (189 of the 190 pairs). The paper traces this to the benchmarks presuming forgetting whenever a test fails
to find a difference, and proposes a rule that puts the burden of proof on the claim. This repository holds the
evaluator that applies the rule, the evaluator outputs it was checked on, and the results behind the paper's tables
and figures.

## The evaluator

```bash
pip install -r requirements.txt
python forget_verdict/forget_verdict.py \
    data/tofu_llama32_1b/released/npo.json \
    data/tofu_llama32_1b/reference_retain90_released.json \
    --base llama32_1b --names forget_verdict/tofu_forget10_names.json
```

It reads the per-item output that OpenUnlearning's TOFU evaluator writes (`TOFU_EVAL.json`), so judging a model needs
no new inference, and returns **shown forgotten**, **not forgotten** (with the reason) or **not enough evidence**,
together with the bound on the distance, the number of authors read, the authors outside the never-trained range and
the forget authors whose names the model produces. See [`forget_verdict/README.md`](forget_verdict/README.md).

`python -m pytest tests` checks that the evaluator reproduces the paper's verdict on every one of the 398 TOFU
checkpoints in `data/` (the 8 released by OpenUnlearning and the 390 public ones, Llama-3.2-1B, 10% split): three are
shown forgotten.

## Contents

| path | what |
|---|---|
| `forget_verdict/` | the evaluator, its README, and the names of TOFU's 20 forget-10 authors |
| `data/tofu_llama32_1b/` | official evaluator outputs: the released retain model (reference), 8 released and 390 public unlearned checkpoints; `verdicts_forget10.json` holds the paper's verdict for each |
| `results/` | the analysis results behind the paper's numbers, one JSON file per analysis (see below) |
| `figures/` | the three figures and the scripts that draw them from `results/` |
| `tests/` | reproduction tests for the evaluator |

## Where each result comes from

| paper | file in `results/` |
|---|---|
| Figure 1; the released checkpoints at every size from 2 to 20 authors | `size_curve.json` |
| Figure 2; the public record at five sizes | `public_record_size.json` |
| Table 2; size against difficulty | `three_way_extensions.json` (Llama-3.2-1B), `three_way_l2_methods.json` (Llama-2-7B) |
| Table 3; the whole metric suite | `suite_burden.json`, `suite3_burden.json` |
| averages over authors | `partial_knowers.json` |
| one reference against a range | `membership_reference.json`, `muse_reference_range.json`, `split_screen.json` |
| refusals and names | `refusing_knowers.json`, `name_witness.json`, `name_sampling.json` |
| Figure 3; calibration on control models | `controls_verdicts.json` |
| Table 4; the TOFU record re-judged | `field_verdicts.json`, `trajectory.json` |
| MUSE, FIUBench, WMDP | `external_burden.json`, `wmdp_burden.json` |
| ranking methods | `ruler_verdicts.json` |

The 162 control models and the remaining evaluator outputs (MUSE, FIUBench, WMDP, retrained checkpoints, trajectories)
will be released separately and linked here; the paper's extended version gives the full protocol.

## Citation

```bibtex
@inproceedings{cao2027samecheckpoint,
  title     = {Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated},
  author    = {Cao, Gongce and Lyu, Mingyang and Chen, Yu and Shen, Guobin and Xie, Jiawei and Jia, Yiyang and
               Peng, Yuxuan and Lu, Enmeng and Yang, Shuai and Wang, Zhengqi and Fan, Jinyu and Zeng, Yi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code: MIT (see `LICENSE`). The evaluator outputs in `data/` derive from TOFU and OpenUnlearning checkpoints and
follow their licenses.
