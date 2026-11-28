"""
Generate the bundled synthetic deep-beam shear dataset
(synthetic_beam_shear.xlsx).

Every value in the file is artificial. The inputs are drawn at random from
typical engineering ranges for reinforced concrete deep beams without shear
reinforcement (no experimental records are copied or resampled), and the
shear capacity Vu is computed from the closed-form model below plus random
scatter. Because the generating model is known, the dataset can be used to
check that OpenFormula recovers real structure: the ACI 318 simplified
one-way shear equation (the demo's default physics baseline) misses the
arch-action, size-effect, reinforcement and bearing factors, and those are
what the search should find.

Columns (units):
    bw     web width (mm)
    b      flange / overall width (mm), equal to bw for rectangular beams
    h      total depth (mm)
    d      effective depth (mm)
    a:M/V  shear span taken as M/V (mm)
    a:STM  shear span used for strut-and-tie models (mm), >= a:M/V
    a/d    shear span-to-depth ratio, a:M/V / d (-)
    Bear   bearing plate length (mm)
    pw     longitudinal reinforcement ratio (%)
    fc     concrete compressive strength (MPa)
    ag     maximum aggregate size (mm)
    fy     longitudinal reinforcement yield strength (MPa); has no effect on
           Vu in this model, so it serves as an uninformative feature
    Vu     shear capacity (kN)

Generating model:
    Vc_ACI = 0.17 * sqrt(fc) * bw * d / 1000                    (kN)
    k_arch = (2.5 / (a/d)) ** 0.9                               arch action
    k_size = sqrt((1 + 300 / (25 * 19)) / (1 + d / (25 * ag)))  size effect
    k_rho  = (pw / 1.5) ** 0.3                                  dowel / reinforcement
    k_bear = (Bear / (0.4 * d)) ** 0.15                         bearing / node size
    Vu     = Vc_ACI * k_arch * k_size * k_rho * k_bear * eps,  ln(eps) ~ N(0, 0.12^2)

Usage:
    python make_synthetic_beam.py            # writes synthetic_beam_shear.xlsx
    python make_synthetic_beam.py --n 1000 --seed 7 --out my_beams.xlsx
"""
import argparse

import numpy as np
import pandas as pd

COLUMNS = ["bw", "b", "h", "d", "a:M/V", "a:STM", "a/d", "Bear", "pw", "fc", "ag", "fy", "Vu"]


def make_synthetic_beams(n=600, seed=2026):
    rng = np.random.default_rng(seed)

    d = np.clip(rng.lognormal(np.log(330), 0.45, n), 130, 1100).round()
    h = (d * rng.uniform(1.08, 1.22, n)).round()
    bw = rng.choice([100, 125, 150, 160, 180, 200, 250, 300, 400, 500],
                    size=n, p=[.05, .08, .25, .12, .08, .2, .08, .07, .04, .03]).astype(float)
    flanged = rng.random(n) < 0.06
    b = np.where(flanged, (bw * rng.uniform(1.3, 3.0, n)).round(), bw)

    a_d = rng.uniform(0.3, 2.5, n).round(2)
    a_mv = (a_d * d).round()
    a_d = (a_mv / d).round(2)  # keep a/d exactly consistent with a:M/V / d
    a_stm = np.where(rng.random(n) < 0.6, (a_mv * rng.uniform(1.0, 1.25, n)).round(), a_mv)

    bear = (np.clip(d * rng.uniform(0.2, 0.6, n), 50, 400) / 10).round() * 10
    pw = np.clip(rng.lognormal(np.log(1.8), 0.5, n), 0.3, 6.0).round(2)
    fc = np.clip(rng.lognormal(np.log(30), 0.35, n), 15, 100).round(1)
    ag = rng.choice([10, 13, 16, 19, 20, 25, 32], size=n, p=[.08, .1, .17, .3, .15, .15, .05]).astype(float)
    fy = (rng.normal(460, 45, n) / 5).round() * 5

    vc_aci = 0.17 * np.sqrt(fc) * bw * d / 1000
    k_arch = (2.5 / a_d) ** 0.9
    k_size = np.sqrt((1 + 300 / (25 * 19)) / (1 + d / (25 * ag)))
    k_rho = (pw / 1.5) ** 0.3
    k_bear = (bear / (0.4 * d)) ** 0.15
    eps = rng.lognormal(0.0, 0.12, n)
    vu = (vc_aci * k_arch * k_size * k_rho * k_bear * eps).round(1)

    df = pd.DataFrame({
        "bw": bw, "b": b, "h": h, "d": d, "a:M/V": a_mv, "a:STM": a_stm, "a/d": a_d,
        "Bear": bear, "pw": pw, "fc": fc, "ag": ag, "fy": fy, "Vu": vu,
    })
    for c in ["bw", "b", "h", "d", "a:M/V", "a:STM", "Bear", "ag", "fy"]:
        df[c] = df[c].astype(int)
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600, help="number of synthetic beams")
    ap.add_argument("--seed", type=int, default=2026, help="random seed")
    ap.add_argument("--out", default="synthetic_beam_shear.xlsx", help="output .xlsx path")
    args = ap.parse_args()
    df = make_synthetic_beams(args.n, args.seed)
    df.to_excel(args.out, index=False)
    print(f"Wrote {len(df)} synthetic beams to {args.out}")


if __name__ == "__main__":
    main()
