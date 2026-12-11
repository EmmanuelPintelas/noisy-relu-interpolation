# Noisy Interpolation by Weight-Decay ReLU Networks in Dimension d ≥ 2

This repository contains the code, the raw results and the figure and table generators for the paper

> Emmanuel Pintelas, *Noisy Interpolation by Weight-Decay ReLU Networks in Dimension d ≥ 2: The Price of
> Interpolation and the Landscape of Overfitting*. Manuscript submitted for publication, 2026.

Every table, figure and number in the numerical parts of the paper is produced by the scripts in `code/` from
the raw outputs in `results/`. These parts are Section 6 of the article, Section SM9 of the supplementary
materials, and the remarks in Section SM8 that cite the computations. The raw outputs are the files from which
the paper was made, unchanged. Three scripts let a reader verify this, at increasing cost.

| Script | What it does | Time |
|---|---|---|
| `code/check_paper_numbers.py` | Recomputes every number and statement that the paper quotes from the experiments, and compares the regenerated tables with the published ones | seconds |
| `code/spot_check.py` | Regenerates every random input from its seed and compares it with the stored data, then re-solves a sample of the published cases from scratch | about 15 minutes |
| `reproduce_all.py` | Re-runs every experiment from scratch, stage by stage, and checks the new results | about 15 hours |

## The computation

The experiments compute exact minimisers of the problem: minimise ‖f‖ subject to f(x_i) = y_i for i = 1, ..., n.
Here ‖·‖ is the Radon-domain total variation norm. It is the representational cost of a two-layer ReLU network
with unregularised biases and an affine skip connection, so minimising it is the same as minimising the weight
decay among networks that fit the data exactly. By the duality lemma of the paper, a minimiser can be found among
combinations of anchored neurons (w·(x − x_k))₊ and an affine function.

`code/cg.py` solves the problem by column generation. A linear programme over the current neurons (solved by
the HiGHS solver of SciPy) alternates with a pricing step, which searches for a neuron whose dual certificate
exceeds 1. In d = 2 the pricing is exact (a sweep over the arcs of directions w between the angles at which a
data point changes side). The final dual vector then certifies a lower bound, which agrees with the primal value
to seven digits in every reported run. In d = 3 the pricing maximises over 3000 directions per anchor, followed
by a fixed-point refinement. The computed values are then upper bounds that we expect, but cannot certify, to be
accurate. In all experiments the design is uniform on the unit ball, f* = 0, σ = 1, and the noise is Gaussian.

## Contents

| Path | Content | Paper items |
|---|---|---|
| `code/cg.py` | Column-generation solver (exact pricing in d = 2, heuristic pricing in d = 3); returns the minimiser, its value and, in d = 2, a certified lower bound | all |
| `code/exp1_scaling.py` | Scaling experiment: V_n, number of neurons, L_p risks on the whole ball and on the inner ball of radius 0.8, tail fractions; saves every minimiser to `sol/` | Figure 2, Tables SM1 and SM2 |
| `code/exp2_pairs.py` | A close pair planted at the origin: linear response and overshoot as functions of the ratio r = ε/δ | Table SM3 |
| `code/exp3_fpc.py` | Stiffness of the fresh-point cost: W_n(f̂(x₀) + e) − V_n, the dual weight of the fresh point, curvature and shape ratio | Table SM4, Sections 6 and SM9.1 |
| `code/exp4_jprice.py` | Pair price J' and tilt of a pair with labels ±1 planted in a sample of the scaling experiment | Figure SM2, Sections 6 and SM9.1 |
| `code/exp6_path.py` | Path of the fresh-point problem (d = 2, n = 100): dual weight along the path, atom changes, kink slopes T₊ and T₋ | Section SM9.1, Remark SM8.9 |
| `code/exp7_curv.py` | Sliding atoms of the minimiser and the curvature of the certificate there | Section SM9.1 |
| `code/exp8_active.py` | The active basis of the minimiser as an interpolation scheme, compared with kernel interpolation on the same points | Table SM5, Sections SM8.5 and SM9.1 |
| `code/make_tables.py` | Tables SM1 to SM3 and Figure 2 from the raw outputs | |
| `code/make_new.py` | Tables SM4 and SM5, the crossover exponents of Section SM9.1, and Figure SM2 | |
| `code/make_phase.py` | Figure 1 (a schematic diagram of the results; it uses no data) | |
| `code/fig_pair.py` | Figure SM1 (re-solves the planted pair, about 2 minutes) | |
| `code/check_paper_numbers.py` | Recomputes and checks every quoted number | |
| `code/spot_check.py` | Regeneration of the random inputs and re-solves of published cases | |
| `code/runtools.py` | Runs one experiment command, skipping the cases that the published files do not contain | |
| `reproduce_all.py` | All experiments from scratch, stage by stage, with logs | |
| `results/` | Raw outputs: one JSON file per experiment and dimension, with one row per case | |
| `results/sol/` | The 64 minimisers of the scaling experiment (NPZ: sample, labels, neurons, coefficients and dual vector), which the other experiments start from | |
| `results/logs/` | Console output of the runs (the rows as they were computed, followed by summary lines); for the stiffness experiment, of the first runs and of the recomputation described below | |
| `outputs/` | The figures and table files as they appear in the paper; `outputs/published/` holds a copy that is never overwritten | |
| `INDEX.txt` | Plain-text list of all files | |

The experiment scripts are numbered in the order in which they were written. Experiment 5, a direct numerical
test of the sum rule of Section SM8.2, is not reported in the paper: the increments D_n are heavy-tailed, and
their sample means were unreliable at the sample sizes that could be computed. Its script is not included.

## Installation

The paper was produced with Python 3.13.5 on Windows 10, with an NVIDIA RTX 3070 Laptop GPU and CUDA 11.8.
`code/cg.py` runs its pricing step with PyTorch in double precision, on the GPU if one is available and otherwise
on the CPU.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For the CUDA 11.8 build of PyTorch that was used for the paper, install PyTorch first with
`pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118`.

## Quick check from the included raw results (seconds)

```bash
python code/check_paper_numbers.py
```

Each line of the output starts with PASS or FAIL, followed by the place in the paper, the claim, and the
recomputed value. A number that the paper prints is compared after rounding the recomputed value to the printed
digits. A bound ("at least", "at most", "between") is checked as stated, and a verbal claim ("about", "does not
decrease") with the tolerance written next to it in the output. The script also compares the table files in
`outputs/` with the copies in `outputs/published/`, and it reports whether the four figure files are
byte-identical to the published ones. With the included results its last line reads
`73 claims checked: 73 pass, 0 fail.`

## Figures and tables from the raw results (about 3 minutes)

```bash
python code/make_tables.py
python code/make_new.py
python code/make_phase.py
python code/fig_pair.py
```

The scripts read `results/` and write to `outputs/`. The figure files carry no time stamp, so with the same
library versions a re-run gives byte-identical files. On the machine used for the paper, all six files are
identical to those in `outputs/published/`, including Figure SM1, whose minimisers `fig_pair.py` computes anew.

## Spot check from scratch (about 15 minutes)

```bash
python code/spot_check.py              # both parts
python code/spot_check.py --part 1     # only the regeneration of the random inputs
```

Part 1 regenerates every random input from its seed and compares it with the stored data: the sample and the
labels of each of the 64 stored minimisers, their values V_n and numbers of neurons, and the fresh points of the
stiffness, path and sliding-atom experiments (through their distance to the sample and the prediction of the
stored minimiser at them). Part 2 re-solves a sample of the published cases from scratch, with the unchanged
experiment scripts in a temporary folder, and compares every stored field except the wall-clock time and the
iteration count. The sample contains the 36 scaling runs with n = 50 and n = 100 in both dimensions, a planted
pair, five stiffness cases (one of them in d = 3 at n = 400), the pair prices at all eight ratios of one
sample in each dimension, the first three steps of all six paths, the complete sliding-atom experiment, and
two active-basis cases. Optimal values must agree to 10⁻⁶ relative in d = 2 and to 10⁻⁴ in d = 3, and all
other fields to 10⁻²; the output reports the largest differences. On the machine used for the paper, all 17
checks pass in about 15 minutes, and every re-solved case reproduces all its stored fields bit for bit.

## Full reproduction from scratch

```bash
python reproduce_all.py                    # all stages, into the folder rerun/
python reproduce_all.py --list             # the stages and the commands they run
python reproduce_all.py stiffness check    # selected stages
```

Each stage writes its raw outputs to `rerun/results/`, the console output of its commands to `rerun/logs/`, and
the stage `figures` writes the figures and tables to `rerun/outputs/`. The stage `check` runs the checker on the
new results. The published files in `results/` and `outputs/` are never modified. The stages after `scaling`
start from the minimisers in `rerun/results/sol/`. If the stage `scaling` has not been run there, the published
minimisers are copied from `results/sol/`. An interrupted stage can be resumed by running it again. (In the
stage `price`, a resumed run starts the first ratio it solves from the stored minimiser of the sample; item 2 of
the next section explains why this can change the last digits of that case.)

| Stage | Script | Paper items | Approximate time |
|---|---|---|---|
| `scaling` | `exp1_scaling.py` | Figure 2, Tables SM1 and SM2 | 6 h |
| `pairs` | `exp2_pairs.py` | Table SM3 | 1 h |
| `stiffness` | `exp3_fpc.py` | Table SM4, Sections 6 and SM9.1 | 3 h |
| `price` | `exp4_jprice.py` | Figure SM2, Sections 6 and SM9.1 | 4 h |
| `path` | `exp6_path.py` | Section SM9.1, Remark SM8.9 | 15 min |
| `curvature` | `exp7_curv.py` | Section SM9.1 | 5 min |
| `active` | `exp8_active.py` | Table SM5, Sections SM8.5 and SM9.1 | 30 min |
| `figures` | the four generators | all figures and tables | 3 min |
| `check` | `check_paper_numbers.py` | every quoted number | seconds |

The times are estimates for the machine used for the paper. They are based on the solve times recorded in the
raw files, which add up to 11 hours for the stages `scaling`, `stiffness` and `price`.

## How the published files were produced

The commands of `reproduce_all.py` reproduce exactly the cases in the published files, in the same order. Three
facts about the original runs explain their form.

1. Some runs at the largest sample sizes were stopped before they had finished every case of their command,
   because of their running time. The scaling run in d = 2 stopped after two of four planned samples at n = 800.
   The stiffness run in d = 2 stopped after 33 of its 64 cases at n = 200 and after 5 of 18 cases at n = 400. The
   pair-price run in d = 2 at n = 200 stopped before the ratios r = 32, 64 and 128 of the last sample, and in
   d = 3 at n = 400 the ratios r = 1 and 2 were computed for the first sample only. The files contain every
   completed case, and the paper reports all of them.
2. The pair-price script starts each ratio from the solution at the previous ratio of the same sample in the same
   run. Two runs were interrupted and resumed in the middle of a sample. In d = 2 at n = 200 the resumed run
   started the last sample at r = 2, and in d = 3 at n = 400 it started the first sample at r = 16, each time from
   the stored minimiser of the sample. `reproduce_all.py` repeats the runs as they were made, so these two cases
   also start from the stored minimiser. (Re-solving them both ways confirmed this: only this start reproduces
   the published values.) A different start reaches the same optimal value, within the stopping tolerance of
   `cg.py`, but can return a slightly different minimiser. In our tests the quantities that depend on it (J', the
   tilt and the overshoot) then changed by relative amounts of up to 6·10⁻⁴ in d = 2 and up to 4·10⁻³ in d = 3.
3. The stiffness script measures the increment D from the enlarged problem with the value f̂(x₀) prescribed at
   the fresh point (the field `W0` of a row). This problem has the value V_n in exact arithmetic. An earlier
   version of the script, used in the first runs, measured D from V_n itself. In d = 3, where the pricing is
   heuristic, this made D sensitive to the accuracy of the stored minimiser. Before submission, every stiffness
   case computed with the earlier version was therefore recomputed with the current script, with the same
   samples and fresh points. These were all cases with n ≤ 200, in both dimensions, and one case in d = 3 at
   n = 400. That case came from an earlier run with four fresh points per sample, which was stopped after it; it
   was recomputed at the fresh point of the run with three fresh points per sample, like the other cases at
   n = 400. In d = 2 the recomputation changed D by at most 3·10⁻⁶ relative. In d = 3 the median change was
   3·10⁻⁶, but a tenth of the cases changed by more than 2.5% and one case by 31%. Two numbers in Section SM9.1
   (the smallest shape ratio and the median dual weight in d = 3) and some entries of Table SM4 changed
   accordingly. Four cases that the first runs had already computed with the current script were recomputed bit
   for bit. The console output of the first runs and of the recomputation is in `results/logs/`.

No computed case was removed from the raw files: the rows of the first stiffness runs were replaced by their
recomputed versions, and every other row is the one that the original run wrote.

## Determinism

All random inputs come from seeded generators (`numpy.random.default_rng`). The seeds are fixed in the scripts
as functions of the dimension, the sample size and the sample index, and part 1 of `spot_check.py` regenerates
them. The linear programmes are solved by HiGHS, which is deterministic for a given input and version, and the
pricing step works in double precision. On the machine used for the paper, repeated runs give identical results,
and runs with the pricing step on the CPU follow the same path as on the GPU, with values that agree to about
10⁻¹¹ relative. On other hardware or with other library versions, the solver can reach the same optimum along a
different path. The last digits of the values, the iteration counts and the wall-clock times can then differ,
and quantities that depend on the particular minimiser can differ as described in item 2 above. In d = 3, where
the pricing is heuristic, a different path can also end at a slightly different value. In the published runs
the enlarged baseline of the stiffness experiment, computed along a different path than V_n, differs from V_n by
at most 7.7·10⁻⁵ relative in d = 3.

## Citation

```bibtex
@unpublished{pintelas2026noisy,
  author = {Pintelas, Emmanuel},
  title  = {Noisy Interpolation by Weight-Decay {ReLU} Networks in Dimension $d\ge2$: The Price of
            Interpolation and the Landscape of Overfitting},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

## License

The code and the raw results in this repository are released under the MIT License (see `LICENSE`).

## Contact

Emmanuel Pintelas, Department of Statistics and Insurance Science, University of Piraeus, Greece
(e.pintelas@unipi.gr).
