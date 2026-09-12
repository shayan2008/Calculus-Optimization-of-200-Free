# 200 m Freestyle Optimizer

A Streamlit app that models the 200 m freestyle (LCM) as a physics and physiology problem, then either **fits a race plan to a target time** or **analyses splits you actually swam**.

Built to answer a question stopwatches can't: given a swimmer's aerobic ceiling and anaerobic reserve, which pacing shape is fastest, and is it survivable?

## What it models

| Component | Detail |
| --- | --- |
| Race decomposition | Start + underwater (0–15 m), surface swimming, three turns + underwaters, finish |
| Underwater velocity | Exponential decay with distance, `v(x) = v∞ + (v₀ − v∞)·exp(−x/d_c)`, integrated forward in small steps |
| D′ reserve | Anaerobic budget spent above critical velocity and partially recovered below it |
| Lactate proxy | One-compartment model: nonlinear production above CV, first-order clearance toward baseline |

The three pieces interact, which is the point: a pacing shape that looks fastest on paper often bottoms out D′ before the last 50, and the model flags that rather than reporting a time no one could hold.

## Two modes

**Target time → fit plan.** Enter a goal (`1:47.23` or `107.23`) and a pacing shape (fast-out, even-ish, negative split). The app fits a scaling factor to surface speeds to hit the target, then reports predicted 50 splits, minimum D′, peak lactate proxy, and a warning if the plan is infeasible.

**Real splits → analyse.** Enter your 4 × 50 splits and underwater distances. The app subtracts estimated underwater time to reconstruct surface speed per lap, classifies the pacing (positive / even-ish / negative), and reports per-wall whether each underwater was actually time-positive.

## Outputs

- Splits table (50 / 100 / 150 / 200 and total)
- Velocity vs distance plot
- D′ and lactate proxy vs time plot
- Lap diagnostics: underwater distance, time, average speed, surface speed estimate
- Export to PNG, CSV and a PDF mini-report; parameter sets save and load as JSON

## Running it

```bash
cd Code
pip install -r requirements.txt
streamlit run app.py
```

## Repository contents

| Path | What it is |
| --- | --- |
| `Code/app.py` | The Streamlit application |
| `Code/requirements.txt` | Dependencies |
| `Code/200m_freestyle_calculus_optimization_report.pdf` | Written report on the model and its derivation |
| `.devcontainer/` | Reproducible dev environment |

## Data you need

Minimum useful input is a set of 4 × 50 splits plus breakout distances at the start and three turns. Default parameter values are illustrative, and meaningful athlete-specific output requires fitting CV, D′ and the decay constants from real trial times, 15 m timings and stroke metrics.

## Limitations

This is a simplified model, not a physiological ground truth. D′ and the lactate proxy are diagnostic tools for comparing pacing strategies against each other, not clinical measurements. Treat the outputs as a way to rank plans, not to predict a time to the hundredth.

Maintained by [Shayan Doroudiani](https://github.com/shayan2008).
