# Results

GLM 5.3 Flash as the task model; each optimizer with its official settings; every number is MORPHEN minus that
optimizer's own program on the same items, in percentage points (pp).

## At a glance

| benchmark | fresh test · 1.2 | fresh test · 1.1 | sealed test · 1.0-lite | development · 1.1 |
|---|---|---|---|---|
| AIME | **+35.6** (2026) | — | — | +31.1 |
| HoVer | **+20.3** | +12.4 | — | +12.6 |
| NATURAL PLAN | **+19.3** | — | +13.7 | +21.0 |
| GPQA | **+9.2** (extended) | +1.7 | +2.5 | +3.6 |
| ToolHop | **+8.5** | +2.2 | +1.3 | +4.7 |
| BIRD | **+4.7** (simple) | +3.2 | +5.0 | +23.2 |
| IFBench | +2.7 | — | — | +1.6 |
| LiveCodeBench | — | — | +13.0 | +20.0 |
| LiveBench | — | — | — | +17.4 |
| HotpotQA | — | +4.2 | — | +3.4 |
| PUPA | — | — | — | +1.2 |
| BFCL | — | — | — | 0.0 |
| τ²-bench | — | — | — | 0.0 |
| **all cells** | **+14.3** (21 cells) | **+4.7** (15 cells) | **+7.1** (15 cells) | **+11.6** (36 cells) |

Mean over GEPA, MIPROv2 and SIMBA, in percentage points over each optimizer's own program. The three tests were frozen
before they were opened and are the numbers to quote; they are separate tests on different items and are never pooled.
Development numbers are post hoc (the components were designed while these outputs were visible): read them as an upper
bound. — : no held-out items for that benchmark in that test. Bold in the 1.2 column: significant after Holm.

## Fresh test (TEST-C, MORPHEN 1.2)

1,323 new items, used nowhere in development or in the earlier tests. MORPHEN 1.2 is 1.1 plus what passed a pre-fixed
gate on selection data: the layer's agents at a higher reasoning effort (AIME, LiveBench, GPQA, BIRD, NATURAL PLAN,
IFBench), and on the tool tasks also 16 steps and one fresh run on an empty or abstained output (ToolHop, HoVer). The
settings and the analysis were pre-registered before any model saw the items, and the items were opened once.

=== "GEPA"

    ![GEPA vs GEPA + MORPHEN](assets/chart-testc-gepa-light.png#only-light)
    ![GEPA vs GEPA + MORPHEN](assets/chart-testc-gepa-dark.png#only-dark)

=== "MIPROv2"

    ![MIPROv2 vs MIPROv2 + MORPHEN](assets/chart-testc-mipro-light.png#only-light)
    ![MIPROv2 vs MIPROv2 + MORPHEN](assets/chart-testc-mipro-dark.png#only-dark)

=== "SIMBA"

    ![SIMBA vs SIMBA + MORPHEN](assets/chart-testc-simba-light.png#only-light)
    ![SIMBA vs SIMBA + MORPHEN](assets/chart-testc-simba-dark.png#only-dark)

=== "Mean of the three"

    ![program vs program + MORPHEN](assets/chart-testc-light.png#only-light)
    ![program vs program + MORPHEN](assets/chart-testc-dark.png#only-dark)

=== "13 benchmarks (development)"

    ![development, 13 benchmarks](assets/chart-dev-light.png#only-light)
    ![development, 13 benchmarks](assets/chart-dev-dark.png#only-dark)

| benchmark (test items per cell) | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN | benchmark mean, 95 % CI |
|---|---|---|---|---|
| AIME 2026 (30, shared) | +36.7 | +43.3 | +26.7 | **+35.6** [+24.4, +47.8] |
| HoVer (100) | +23.0 | +19.0 | +19.0 | **+20.3** [+16.0, +25.0] |
| NATURAL PLAN (50) | +18.0 | +22.0 | +18.0 | **+19.3** [+13.3, +26.0] |
| GPQA-extended (33) | +12.1 | +6.1 | +9.4 | **+9.2** [+2.1, +16.4] |
| ToolHop (98) | +12.1 | +6.1 | +7.1 | **+8.5** [+4.7, +12.5] |
| BIRD simple (100) | +5.0 | +5.0 | +4.0 | **+4.7** [+1.3, +8.0] |
| IFBench (50) | +7.7 | 0.0 | +0.3 | +2.7 [−0.2, +5.9] |
| **mean** | +16.4 | +14.5 | +12.1 | **+14.3** [+11.9, +16.8] |

Every pre-registered claim holds, in order: 1.2 beats the program (+14.3, p = 0.0001); 1.2 beats 1.1 on the same items
(**+2.8** [+1.3, +4.3]); and 1.2 beats the program run at the same high reasoning effort (**+6.4** [+4.3, +8.5]), so
the gain is the layer, not just more thinking: on HoVer, ToolHop and BIRD that effort-matched control (2.75× the program; 1.2 costs 7.7×) gains under two
points. The exception, reported as is: on GPQA-extended (+14.4) and IFBench (+4.1) the program at high effort alone
beats 1.2, whose program form keeps the task model's effort; those two reward thinking more than extra forms. Against dollar-matched self-consistency at the same effort (three program samples and a vote), the layer's extra gain is **+6.0 pp [+0.7, +11.3] on NATURAL PLAN**; on AIME it is +6.7 [−1.1, +15.6] (not shown) and on GPQA −7.2 (research/stage1-20261204).

## How far this design goes (TEST-C)

On TEST-C the best of 1.2's own forms per item, picked with the label (an oracle), would reach **90.0 %**; 1.2 reaches **86.0 %** and the program **71.7 %** (mean of the 21 cells). So 1.2 takes **14.3 of the 18.3 pp** between the program and that oracle (78 %). The rest is not within reach of a better selection rule: re-fitting the rule on which forms agree gains nothing out of sample (−0.3 pp on the development rows), and the one label-free variant that looked better post hoc on TEST-C (a vote with the program at high effort, +1.45 pp, mostly GPQA) is not supported by the selection data, so it was not adopted. 7.6 % of the test items are solved by no form at all; those need better forms, not better selection. This is why 1.3.1 changes safety and cost, not accuracy ([`research/stage0-20261203`](https://github.com/daglar-dragomirov/morphen/tree/main/research/stage0-20261203)).

## Fresh test (TEST-B, MORPHEN 1.1)

1,010 new items, used nowhere in development or in the sealed test. The 1.1 policy (per task: `lite` for BIRD,
GPQA and HotpotQA, `full` for HoVer and ToolHop, the do-no-harm switch) and the analysis were pre-registered before
any model saw them, and the items were opened once.

<figure class="tb-figure" markdown>
![TEST-B: the program and the program with MORPHEN 1.1](assets/chart-testb-light.png#only-light)
![TEST-B: the program and the program with MORPHEN 1.1](assets/chart-testb-dark.png#only-dark)
</figure>

| benchmark (test items) | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN | benchmark mean, 95 % CI |
|---|---|---|---|---|
| HoVer (150) | +12.7 | +8.0 | +16.7 | **+12.4** [+8.9, +16.4] |
| HotpotQA (200) | +7.0 | +3.0 | +2.5 | **+4.2** [+1.8, +6.8] |
| BIRD (300) | 0.0 | +5.0 | +4.7 | **+3.2** [+0.9, +5.7] |
| ToolHop (200) | +3.5 | +3.5 | −0.5 | +2.2 [−0.5, +5.0] |
| GPQA (160) | +0.6 | +4.4 | 0.0 | +1.7 [−1.5, +4.8] |
| **mean** | +4.8 | +4.8 | +4.7 | **+4.7** [+3.4, +6.1] |

Bold: significant (one-sided α = 0.025, Holm over the five benchmarks; the mean: p = 0.0001). Pre-registered
expectation: about +6 pp. On the same items MORPHEN 1.0-lite gains +2.5 pp, so 1.1 adds **+2.2 pp** [+1.5, +3.0] over 1.0.
On HoVer the set merge beats merging three samples of the program by **+7.1 pp** [+4.4, +10.2]: the gain is not just
more sampling.

Descriptive, not tested:

- `full` everywhere plus the verifier (the development policy): +5.2 pp [+3.9, +6.5] over the program, half a point
  above the frozen policy.
- The agent on its own is 6.8 pp *below* the program: it helps only inside the selection rule.
- BIRD gains grow with difficulty: +2.4 (simple), +2.9 (moderate), +6.9 pp (challenging). These BIRD items are
  easier than the development ones (programs solve about 56 %), which is why the gain is far below development.

The pre-registration and the full report are in `research/reports/` (`PREREG-TESTB-20261121.md`,
`RESULT-TRIBES11-TESTB-20261121.md`); every number above is in `research/results/testb_result.json`.

## Sealed test (TEST-A, MORPHEN 1.0-lite)

Opened once, after the rule and every per-task decision were frozen.

| benchmark (test items) | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN |
|---|---|---|---|
| NATURAL PLAN (200) | **+13.5** | **+17.0** | **+10.5** |
| LiveCodeBench (82) | **+11.0** | **+14.6** | **+13.4** |
| BIRD (200) | +2.5 | **+9.0** | +3.5 |
| GPQA (80) | +3.8 | 0.0 | +3.8 |
| ToolHop (200) | +2.5 | +2.0 | −0.5 (1 item of 200) |
| **mean** | **+6.7** | **+8.5** | **+6.1** |

Bold: 95 % confidence interval above zero. No cell has its interval below zero. Mean over the 15 cells: **+7.1 pp**.

## Development (MORPHEN 1.1)

13 benchmarks (AIME, GPQA, LiveBench, LiveCodeBench, HotpotQA, HoVer, IFBench, PUPA, BFCL, τ²-bench, NATURAL PLAN,
BIRD, ToolHop) × 3 optimizers = 36 cells, post hoc.

| benchmark | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN |
|---|---|---|---|
| AIME | +38.0 | +23.3 | +32.0 |
| BIRD | +28.5 | +15.0 | +26.0 |
| NATURAL PLAN | +24.0 | +18.0 | +21.0 |
| LiveCodeBench | +20.0 | +20.0 | +20.0 |
| LiveBench | +15.3 | +21.4 | +15.6 |
| HoVer | +12.3 | +9.7 | +15.7 |
| ToolHop | +9.0 | +0.5 | +4.5 |
| HotpotQA | +2.7 | +1.7 | +5.7 |
| GPQA | +0.8 | +9.3 | +0.8 |
| IFBench | +2.2 | 0.0 | +2.6 |
| PUPA | +1.7 | 0.0 | +1.8 |
| τ²-bench | 0.0 | — | — |
| BFCL | 0.0 | — | 0.0 |

| | MORPHEN 1.1 | 1.0 full | 1.0 lite |
|---|---|---|---|
| GEPA + MORPHEN | +11.9 | +10.1 | +9.3 |
| MIPROv2 + MORPHEN | +10.8 | +8.7 | +8.4 |
| SIMBA + MORPHEN | +12.1 | +9.6 | +8.9 |
| **all 36 cells** | **+11.6** | **+9.5** | **+8.9** |

No cell below the program. What 1.1 adds over 1.0 here: BIRD agents that can run SQL, the set merge on HoVer, the
abstention check on ToolHop, the verifier on AIME, LiveBench and LiveCodeBench, and a per-task choice of `lite` or `full`
(every choice made on selection data). These numbers are post hoc; the per-cell audit and the frozen decisions are in
`research/reports/FABLE-FREEZE-TESTB-20261120.md`.

## Other task models: Claude Haiku 5.5 and GPT-6 Luna

MORPHEN 1.2 with every role on another task model, over the same three optimizers. A small development run (30
selection and 30 report items per cell, post hoc): it shows the trend, it is not a test.

| task model | cells | program | **program + MORPHEN** | gain | cells below the program |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 29 | 78.8 | **85.2** | **+6.4 pp** | 3 |
| GPT-6 Luna | 29 | 68.8 | **83.4** | **+14.7 pp** | 2 |

=== "Claude Haiku 5.5"

    ![Claude Haiku 5.5: program vs program + MORPHEN](assets/chart-xm-haiku-light.png#only-light)
    ![Claude Haiku 5.5: program vs program + MORPHEN](assets/chart-xm-haiku-dark.png#only-dark)

=== "GPT-6 Luna"

    ![GPT-6 Luna: program vs program + MORPHEN](assets/chart-xm-luna-light.png#only-light)
    ![GPT-6 Luna: program vs program + MORPHEN](assets/chart-xm-luna-dark.png#only-dark)

**Claude Haiku 5.5**, gain in pp over each optimizer's own program:

| benchmark | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN |
|---|---|---|---|
| AIME 2026 | +6.7 | +20.0 | — |
| BIRD | +16.7 | +10.0 | +26.7 |
| NATURAL PLAN | +6.7 | +10.0 | +6.7 |
| LiveCodeBench | +23.3 | +10.0 | — |
| LiveBench | +9.3 | +3.2 | +12.2 |
| ToolHop | +10.0 | +10.0 | −3.3 |
| HoVer | −6.7 | 0.0 | — |
| HotpotQA | 0.0 | +3.3 | — |
| GPQA | 0.0 | +3.3 | +6.7 |
| IFBench | −5.8 | +6.7 | 0.0 |
| PUPA | — | 0.0 (off) | — |
| BFCL | 0.0 (off) | 0.0 (off) | — |

**GPT-6 Luna**:

| benchmark | GEPA + MORPHEN | MIPROv2 + MORPHEN | SIMBA + MORPHEN |
|---|---|---|---|
| AIME 2026 | +63.3 | +76.7 | — |
| BIRD | +16.6 | +23.4 | +33.3 |
| NATURAL PLAN | +13.3 | +13.3 | +26.7 |
| LiveCodeBench | +3.3 | +6.7 | — |
| LiveBench | +10.0 | +15.0 | +19.1 |
| ToolHop | +23.3 | +16.7 | +13.3 |
| HoVer | +16.6 | −3.4 | — |
| HotpotQA | +13.3 | excluded¹ | — |
| GPQA | 0.0 | +6.6 | +3.3 |
| IFBench | +7.7 | −0.3 | +7.8 |
| PUPA | 0.0 (off) | 0.0 (off) | — |
| BFCL | 0.0 (off) | 0.0 (off) | — |

(off): the layer was switched off, MORPHEN = the program (BFCL: the layer has no usable output there; PUPA: a wiring
problem in this run). —: not run (τ²-bench was not run at all; its episodes were too slow for the budget).
¹ The optimized program scores 0 on this cell, so there is no fair baseline; it is left out of every mean.
On AIME, Luna's program runs at a low reasoning effort and MORPHEN's agents at a high one (the 1.2 setting), so most of
that gain is the agents thinking longer. Every number is in `research/results/crossmodel_dev.json`.

## FNXL (financial token labeling)

GEPA vs GEPA + MORPHEN 1.0 on the FLARE FNXL test (318 sentences):

| | item score | macro-F1 | micro-F1 |
|---|---|---|---|
| GEPA | 0.600 | 0.376 | 0.393 |
| GEPA + MORPHEN (full) | 0.605 | **0.437** | **0.459** |
