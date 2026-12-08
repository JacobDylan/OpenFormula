# OpenFormula

**A physics-informed symbolic regression tool: start from a known physics
relationship and let evolutionary search discover what it's missing.**

## The idea in one sentence

You give OpenFormula a dataset and (optionally) a known physics formula; it
runs an evolutionary search — Gene Expression Programming (GEP) — to find
symbolic math terms that explain the *leftover* part of your data the
formula doesn't already capture, and tells you which terms and variable
interactions show up again and again across many independent runs.

If you don't have a known formula for your problem, it will just search
directly for terms that explain the target itself.

```
Fitness:  error( target, physics(x) + GEP(x) )
```

GEP is only rewarded for the part the known physics doesn't already
explain (or, in multiplicative mode, the fractional correction the physics
baseline is still missing).

## Why this exists

A lot of applied science and engineering already has decades of
closed-form equations — design codes, simplified physical models,
empirical laws — that get you most of the way to predicting some outcome,
but not all the way. The usual next step is either:

- **Throw the whole thing at a black-box ML model** (random forest, neural
  net, etc.), which can fit the data well but gives you no insight into
  *what* it learned or *why* — and quietly discards the physics you
  already know is true.
- **Manually guess-and-check additional correction terms**, which is slow
  and easy to bias toward whatever you expected to find.

OpenFormula sits in between: it keeps your known physics as a fixed
baseline, and only asks the evolutionary search to explain the residual.
Because GEP evolves actual symbolic expressions (not black-box weights),
every result it reports is a human-readable term like `d**2/a` or
`1/sqrt(fc)`, not an opaque number.

## Why trust what it finds

A single evolutionary run can "discover" a term just by random luck. To
guard against that, OpenFormula never relies on one run: it repeats the
search across many independent random seeds, *and* across several
different training-data sizes (e.g. "what if you'd only had 5% of this
data" vs. "what if you'd had 75% of it"), then reports the terms and
interactions that keep showing up across that whole sweep, not just the
single best-scoring run. A term that survives dozens of random restarts
and multiple training-data regimes is much more likely to be a genuine
signal than a one-off fluke.

## Quick start (app)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

or just run `./run_app.sh` (Linux/macOS) / double-click `run_app.bat`
(Windows) after installing the requirements once.

Then in the browser:

1. **Dataset** — upload your own `.csv`/`.xlsx` file, or pick the
   built-in synthetic demo dataset to try it out immediately (see below). If your
   rows come from several source studies, turn on **study-aware runs** and
   pick the study-ID column (see [Study-aware mode](#study-aware-mode)).
2. **Response & feature variables** — pick the target column and the
   candidate feature columns. Non-numeric columns are flagged and you'll
   be prompted to one-hot encode or drop them. A column you leave out of the
   features can still be used in the physics formula (step 3); it will never
   appear in a learned term.
3. **Physical knowledge (optional)** — pick a built-in known formula from
   the dropdown (each shown with its equation and purpose inline), or type
   your own, referencing the feature columns directly, e.g.
   `0.17*sqrt(fc)*bw*d/1000`. Allowed operators: `+ - * / **`, and
   functions `sqrt log log10 log2 exp abs min max sin cos tan power pi`.
   Choose additive (`physics + GEP(x)`) or multiplicative
   (`physics * (1 + GEP(x))`) combination mode. Leave the formula blank to
   have GEP fit the target directly.
4. **Search settings** — equation complexity (head length / number of
   genes), generations, population size, tournament size, number of elites
   carried unchanged between generations (default 3), Hall-of-Fame size,
   the training-data-availability sweep (e.g. `0.05, 0.1, 0.25, 0.5`), and
   how many random seeds to run per level.
5. **Run search** — progress and a live ETA are shown as it works through
   every seed × training-level combination.
6. **Results** — ranked term/interaction tables, predicted-vs-actual plots
   for the top recurring terms (compared against the physics-only
   baseline), equation-building tools (OLS/Ridge regression on the
   discovered terms, or hand-picking your own), and a downloadable HTML
   report documenting the dataset, formulas, fit statistics, plots, and
   every hyperparameter actually used in that run. The report also lists
   every detected interaction term and feature (share of all solutions, of
   accepted solutions, and at each training level) and embeds a CSV of
   every recorded final equation with its R² values. You can optionally
   upload a separate **external test set** in the report tab: it is used
   nowhere else, and every final equation, the physics formula, each top
   term and the combined equation are scored on it in the report.

Note: column names that aren't valid Python identifiers (e.g. `a/d`,
`f'c`) are automatically mapped to safe names — use the mapping shown in
the app when writing your own physics formula.

## Command-line pipeline (no UI)

Useful for large/unattended sweeps.

```bash
python run_sweep.py --data mydata.csv --target y \
    --physics "0.17*sqrt(fc)*bw*d/1000" \
    --seeds 0-19 --ptrains 0.05,0.1,0.25,0.5 \
    --generations 750 --pop-size 100 --head-length 2 --n-genes 2 \
    --out results/sweep_results.csv

python parse_terms.py --in results/sweep_results.csv \
    --out-dir results/term_report --by-ptrain
```

`run_sweep.py --help` lists every knob (equation complexity, tournament
size, `--elites`, Hall-of-Fame size, validation fraction, `--group-col`
for study-aware splits, etc). Columns left out of `--features` can still be
used in `--physics` without ever appearing in a learned term. Results are appended to the CSV after every
run, so an interrupted sweep loses nothing (use `--fresh` or a new `--out`
file when the column set changes between versions).

## Study-aware mode

When a dataset pools specimens from many test programs, a random row split
lets the same study appear in both training and validation, which
overstates how well an equation generalizes. Study-aware mode (the toggle
in step 1, or `--group-col` on the CLI) splits by whole studies instead:

- Each training level is a fraction of all rows. Each seed shuffles the
  study IDs and adds whole studies to training until the next one would
  overshoot the target; a random subset of that next study fills the
  target exactly, and the rest of that study is left out of the run.
  Every remaining study is validation, so no study is in both.
- If a shuffle would leave no validation study (e.g. one very large study
  drawn last at a high training level), the next shuffle from the same
  seed is used; `n_reshuffles` records this, and runs stay reproducible.
- GEP still evolves on training MAE. Each run's final solution is the
  recorded one with the highest R² on its training + validation studies,
  and the results' R² gate is applied to those run winners.
- There is no internal test set in this mode; use the report's external
  test set upload for a truly independent check.
- The equation-building regression fit also holds out whole studies.

## Built-in demo dataset

OpenFormula ships with one demo dataset, and it is **entirely synthetic**:
`synthetic_beam_shear.xlsx`, 600 artificial reinforced concrete deep beams
without shear reinforcement, generated by `make_synthetic_beam.py`. No
experimental records are included or resampled. It uses the same features as
a typical deep-beam shear database:

| Column | Meaning (units) |
|---|---|
| `bw`, `b` | web width and flange/overall width (mm) |
| `h`, `d` | total and effective depth (mm) |
| `a:M/V`, `a:STM`, `a/d` | shear span as M/V, shear span for strut-and-tie models (mm), and a/d (-) |
| `Bear` | bearing plate length (mm) |
| `pw` | longitudinal reinforcement ratio (%) |
| `fc`, `fy` | concrete compressive strength and steel yield strength (MPa) |
| `ag` | maximum aggregate size (mm) |
| `Vu` | shear capacity (kN), the target |

`Vu` is the ACI 318 simplified one-way shear capacity
`0.17*sqrt(fc)*bw*d/1000` multiplied by known factors plus random scatter:

```
Vu = Vc_ACI * (2.5/(a/d))**0.9                              # arch action
            * sqrt((1 + 300/(25*19)) / (1 + d/(25*ag)))     # size effect
            * (pw/1.5)**0.3                                 # reinforcement
            * (Bear/(0.4*d))**0.15                          # bearing
            * eps,   ln(eps) ~ N(0, 0.12**2)
```

`fy` has no effect and acts as a decoy feature. The demo pre-selects the
ACI 318 formula as the physics baseline, so a search should rediscover the
missing a/d, size-effect, reinforcement and bearing factors and ignore `fy`.
Because the true model is known, this is a convenient way to check the tool
before applying it to your own data. Regenerate or resize it with
`python make_synthetic_beam.py --n 1000 --seed 7 --out my_beams.xlsx`.

The known-formula dropdown also includes published code and literature
equations for other problems (ACI 318 one-way and punching shear, CSA
A23.3 punching shear, Bolomey's law, Waldron and Skillen splice strength,
corrosion-reduced flexural capacity, an Abrams/fib strength-age law, and
others) for use with your own uploaded data; each one names the columns it
needs. Pick one from the dropdown, edit it, or clear it back to
"(none / custom)" to have GEP fit the target directly.

## What you get out of it

- **Results tab** — ranked term/interaction tables, auto-generated
  predicted-vs-actual plots for the top recurring terms, a breakdown of
  which input ranges the model can actually be trusted over, and one-click
  CSV downloads of the raw results, ranked main effects, ranked terms,
  term/feature presence (all / accepted / per training level), and every
  final equation with its R² values.
- **Equation building tab** — turn the discovered terms into an actual
  usable equation: fit a proper held-out-tested weighted regression (OLS
  or Ridge) combining the physics baseline with the top terms, or
  hand-pick and tune terms yourself, then generate a polished, shareable
  HTML report summarizing the whole run (dataset, formulas, search
  settings/hyperparameters, fit statistics, and the supporting plots).

## Files

- `gep_core.py` — the GEP evolution engine (dataset/physics-formula
  agnostic).
- `run_sweep.py` — CLI + `sweep()` generator that drives multi-seed ×
  multi-training-availability runs (used by both the CLI and the app).
- `parse_terms.py` — sympy-based term/interaction tallying, CLI + reusable
  `parse_results_df()`.
- `app.py` — the Streamlit UI wrapping all of the above, including the
  built-in demo dataset and known-formula library.
- `synthetic_beam_shear.xlsx` — the bundled synthetic demo dataset (see
  above).
- `make_synthetic_beam.py` — the script that generates it.
- `CITATION.cff` — citation metadata (drives GitHub's "Cite this
  repository" button).

## Practical notes

- **Runs entirely on your own machine** — nothing is uploaded anywhere,
  there's no external service involved.
- **Runtime depends on your search settings** — a small, quick sweep (few
  seeds, few training levels, low generations) can finish in a minute or
  two; a thorough sweep (many seeds × many training levels × hundreds of
  generations) can take from several minutes to a few hours. The app shows
  live progress and an ETA after the first run completes.
- **You don't need to know GEP or evolutionary search to use it** — the
  defaults are sensible starting points, and every control has an inline
  explanation of what it does and why you'd change it.

## Citation

If you use OpenFormula in your work, please cite it (GitHub's **Cite this
repository** button, generated from `CITATION.cff`, gives APA and BibTeX):

> Murphy, J.D. (2026). OpenFormula (Version 1.3.0) [Software]. DesignSafe-CI
> Data Depot, PRJ-6562. https://doi.org/10.17603/ds2-5qmh-2f34

## Caveats

- The physics-formula parser whitelists a small set of operators/functions
  via `ast` inspection — it's meant to stop typos/unsupported syntax, not
  to sandbox arbitrary untrusted input from strangers on the internet.
  Don't expose a hosted instance of this app to untrusted users without
  additional hardening.
