# MORPHEN Stage 1: dollar-matched self-consistency at high effort (2026-12-03/04)

This implements section 4.2 of `C:\projects\rider-4d\docs\MORPHEN-FINAL-ANALYSIS-FABLE-20261203.md`. The decision
rule below was fixed in that section before any sample was drawn.

**Question.** Is MORPHEN 1.2's gain over the effort-matched control larger than what self-consistency buys at the
same effort?

## Design

The cells' own programs ran at reasoning effort high (`rigid_hi` settings) and drew **three new independent
samples** per item.
- SC@3 is a majority vote over the task's answer key: AIME math normal form, GPQA letter, NATURAL PLAN parsed plan.
- Ties go to the first sample. A dead sample does not vote.
- "One sample" is sample 1.

Setup:
- **Items:** the TEST-C items of AIME 2026 (30 × 3 cells), NATURAL PLAN (50 × 3) and GPQA-extended (33 + 33 + 32);
  338 item-cells, 1,014 rows.
- **Model:** GLM 5.3 Flash on wafer/us, one seed.
- **Budget proxy:** `morphen-stage1-proxy`, with a hard cap of $12.

Per benchmark, D = (1.2 − control on TEST-C) − (SC@3 − one sample). D is item-paired and averaged over the cells.
The bootstrap uses 10,000 draws with seed 23, as the registered TEST-C endpoint.

**Rule:** "the layer's gain exceeds self-consistency at equal effort" holds on a benchmark iff the lower 95 % bound
of D is > 0.

The 1.2 and control rows per item are the registered TEST-C rows. They are reproduced exactly from
`research/stage0-20261203/data/tc_items.jsonl`.

## Result

Cost: **$1.26**, against $9.5–10.3 estimated. wafer/us costs much less per high-effort row than the TEST-C
measurements. No row was dead.

| benchmark (item-cells) | one sample | SC@3 | SC@3 − one | control (TEST-C) | 1.2 (TEST-C) | 1.2 − control | **D** [95 %] | verdict |
|---|---|---|---|---|---|---|---|---|
| AIME 2026 (90) | 86.67 | 93.33 | +6.67 [+2.22, +13.33] | 83.33 | 96.67 | +13.33 [+6.67, +21.11] | **+6.67 [−1.11, +15.56]** | not shown |
| NATURAL PLAN (150) | 92.00 | 94.67 | +2.67 [+0.67, +5.33] | 90.00 | 98.67 | +8.67 [+4.00, +13.33] | **+6.00 [+0.67, +11.33]** | **holds** |
| GPQA-extended (98) | 74.43 | 76.48 | +2.05 [−3.06, +7.17] | 78.60 | 73.42 | −5.18 [−13.42, +3.06] | **−7.23 [−17.49, +2.94]** | not shown |

Descriptive, not part of the rule: SC@3 minus the TEST-C control is +10.0 [+1.1, +18.9] on AIME, +4.67
[−0.67, +10.0] on NATURAL PLAN and −2.11 [−9.41, +5.93] on GPQA.

Against the expectation in the analysis (holds on AIME and NATURAL PLAN, fails on GPQA):
- **NATURAL PLAN holds.** The layer's gain there is more than three samples and a vote at the same effort.
- **AIME is inconclusive.** D is positive (+6.7), but its interval includes zero. On AIME, a vote over three
  high-effort samples is itself worth +6.7 pp.
- **GPQA, as expected,** rewards thinking over forms. The control already beats 1.2 there, so no layer claim is made.

What it changes in the paper:
- "Beyond compute" is claimed for the tool and retrieval tasks (HoVer, ToolHop, BIRD), where the effort-matched
  control gains under 2 pp, **and for NATURAL PLAN**, where it also beats dollar-matched self-consistency.
- On AIME the paper reports D with its interval and makes no claim.
- On GPQA and IFBench the paper keeps the existing exception: there, more thinking beats more forms.

## Deviations

- **Mixed providers inside D.** The SC@3 rows are new and ran on wafer/us. The 1.2 and control rows are the
  registered TEST-C rows on open-inference. Each of the two differences in D stays inside one provider: 1.2 − control
  on open-inference, SC@3 − one on wafer. Their difference mixes the two. A provider that is better at high effort
  would move the second term, not the first.
- **One seed.** That was the plan.

## Files

| file | content |
|---|---|
| `make_contracts.py` | builds the per-cell contracts: the items, the program, and `rigid_hi` with three sample labels |
| `run_stage1.py` | runs the cells through the budget proxy and refuses to start a cell when the proxy is down |
| `patch_proxy.py` | the proxy patch: GLM pinned to wafer/us, per-cell tags |
| `analyze.py` | the fixed analysis (no model call) |
| `result-full.json` | per-cell costs and liveness, per-benchmark numbers |
| `run-full.log` | the run log |
| `result-smoke.json` | the smoke run ($0.031) that checked effort = high in the ledger before the full run |

The rows themselves stay on the research server, under `/root/morphen-stage1/runs/full/`.
