# Virtual BMS for series lithium iron phosphate packs: code, registration log and results (paper 1)

This release accompanies the paper *A virtual battery management system for series lithium iron phosphate packs: preregistered
evaluation of joint cell-state estimation, decision errors and microcontroller cost* (Younggyu Kim).
It contains everything behind the tables and figures of the paper and its supplementary material, except the public
data sets, which must be obtained from their original repositories.

Zenodo record (code, registration log, results and generated packs): https://doi.org/10.5281/zenodo.24882872
(version 1.1; the DOI 10.5281/zenodo.24880751 always resolves to the latest version).

## Where the files are

| Location | Content |
|---|---|
| GitHub repository (https://github.com/KikETs/Virtual_BMS) and `code_and_registration.zip` on Zenodo | `py/` simulation, estimation, evaluation and figure code; `board/` single-precision C port, firmware project for the NUCLEO-H563ZI and board/host outputs; `registration/` registration log; `requirements.txt` |
| `results.zip` (Zenodo only) | tuning results, evaluation rows (`*.jsonl`), verdict files (`verdict.md`, `summary.md`), fitted cell models, logs |
| `packs_*.zip` (Zenodo only) | generated virtual packs with true cell states and decision truths |
| `SHA256SUMS.txt` (Zenodo only) | SHA-256 of every uploaded file |

## Registration log

`registration/experiment-design.md` is the registered design with its 45 supplements, appended in time order
(written in Korean). `registration/REGISTRY.md` lists the SHA-256 of the file after each addition, with the time
stamp recorded by the author. No third-party registry was used, so the time stamps cannot be verified independently.
What can be checked is that the log was only ever appended to:

```
python py/verify_registry.py registration/experiment-design.md registration/REGISTRY.md
```

reports, for each of the 48 registry lines, the prefix of the final file that has the listed hash. One line
(2026-12-04 03:28) matches only after removing the newline that was inserted before the heading of supplement 27 one
minute later; this correction is itself listed in `REGISTRY.md` (03:29).

Code versions are named in the supplements by the first 16 hexadecimal digits of their SHA-256. Some scripts were
changed after they were named (each change is recorded in a later supplement), so the released file can differ from
the version named in an earlier supplement.

## Experiments, code and results

The main scripts are listed below; the docstring at the top of each script names its inputs and outputs, and the
supplements name the exact files used.

| Step | Code (`py/`) | Results (`results/`) |
|---|---|---|
| Virtual LFP cell (supplements 1-4) | `lfp_cell.py`, `fit_lfp.py`, `check_lfp.py`, `uccs_ocv_branches.py` | `lfp_cell` |
| Estimator cell models | `char_virtual.py`, `char_pulse.py`, `ecm.py`, `ecm_fit.py`, `ecm_rmap.py` | `ecm` |
| E1: end events as measurements | `pack_sim.py`, `scenarios.py`, `batch_packs.py`, `estimators.py`, `tune*.py`, `eval_virtual.py`, `verdict_virtual.py`, `diag_events*.py` | `packs` (`packs_E1.zip`), `tuning*`, `eval_virtual`, `diag_events` |
| E1: real data | `real_convert.py`, `real_data.py`, `fit_real.py`, `real_eval.py`, `real_verdict.py` | `ecm_real`, `eval_real` |
| E2: treatments by rest type | `run_pack.py`, `batch_packs_b.py`, `truth_dec.py`, `decisions.py`, `eval_b.py`, `verdict_b.py` | `packs_b` (`packs_E2.zip`), `eval_b` |
| E3: end visits x parking current | `run_pack_v3.py`, `batch_packs_v3.py`, `batch_truth_dec.py`, `eval_v3.py`, `verdict_v3.py`, `posthoc_v3/` | `packs_v3` (`packs_v3_E3_E5.zip`), `eval_v3` |
| E4: resistance map | `batch_packs_v4.py`, `eval_v4.py`, `verdict_v4.py`, `posthoc_v4/` | `packs_v4` (`packs_v4_E4.zip`), `eval_v4` |
| E5: cell-model mismatch | `dev_mismatch.py`, `eval_mm.py`, `verdict_mm.py` | `dev_mismatch`, `eval_mm` (test packs from `packs_v3`) |
| E6: new test packs | `dev_improve.py`, `batch_packs_v5.py`, `eval_mm2.py`, `verdict_mm2.py` | `dev_improve`, `packs_v5` (`packs_v5_E6.zip`), `eval_mm2` |
| Real-data checks after E4 and E5 | `real_soe*.py`, `real_mm.py`, `real_mm2.py` | `eval_real_soe`, `eval_real_mm` |
| Microcontroller cost | `board/` (`bms_est.c`, `configs.c`, `run_all.c`, `gen_vectors.py`, `compare.py`, `fw/`) | `results/board`, `board/board_out*`, `board/host_out`, `board/host_dbl` |
| Figures 1-7 | `figs/` (`figcommon.py` holds the registered pack-value and condition-ratio rules) | written to the manuscript folder |

## Running the code

- Simulations and evaluations: Python 3.12.6 with the packages in `requirements.txt` (PyBaMM 26.8).
- Figures: matplotlib 3.9.2.
- Firmware: `board/fw/Makefile` (GNU Arm toolchain), NUCLEO-H563ZI board.
- The scripts use absolute paths with the project root `D:\VirtualBMS` (code in `py\`, results in `results\`,
  public data in `data\`). Unpack the archives into such a root, or change the paths at the top of each script.

## Not included

- The public data sets used for the cell fit (UCCS A123), the drive cycles, and the real-data checks (ELERIX,
  ESSL2/CellToPack, 5S1P). Download them from their original repositories (references in the paper) into
  `data\uccs` and `data\real`. `results/lfp_cell` contains the measured C/30 curves of the UCCS A123 cell
  resampled onto the SOC grid of the model check, which are needed to redraw Fig. 2.
- The first E1 pack set, generated with a simulator defect and replaced before any reported result
  (supplement 11).

## Licences

Code (`py/`, `board/`): MIT licence (`LICENSE`). Registration log, results and generated packs: CC BY 4.0.
