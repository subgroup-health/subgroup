from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_screening_csv(csv_path):
    """Loads a screening CSV and computes counts for z-tests and chi-square."""
    df = pd.read_csv(csv_path)
    required = {"group", "screened_pct", "n_eligible"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    df = df.copy()
    df["group"] = df["group"].astype(str).str.strip()
    df["screened_pct"] = pd.to_numeric(df["screened_pct"], errors="coerce")
    df["n_eligible"] = pd.to_numeric(df["n_eligible"], errors="coerce")
    df = df.dropna(subset=["group", "screened_pct", "n_eligible"])

    df["n_eligible"] = df["n_eligible"].round().astype(int)
    df["screened_n"] = ((df["screened_pct"] / 100.0) * df["n_eligible"]).round().astype(int)
    df["unscreened_n"] = (df["n_eligible"] - df["screened_n"]).clip(lower=0)
    return df


def add_95_ci(df):
    """Adds one-proportion Wald 95% confidence intervals (in percentage points)."""
    out = df.copy()
    p = out["screened_n"] / out["n_eligible"]
    se = np.sqrt(p * (1.0 - p) / out["n_eligible"])
    z_crit = stats.norm.ppf(0.975)

    out["ci_low_pct"] = ((p - z_crit * se) * 100.0).clip(lower=0.0).round(2)
    out["ci_high_pct"] = ((p + z_crit * se) * 100.0).clip(upper=100.0).round(2)
    out["moe_pct"] = (z_crit * se * 100.0).round(2)
    return out


def two_prop_z_test(df, group_a, group_b):
    """Two-proportion z-test and 95% CI for difference (A minus B) in percentage points."""
    row_a = df.loc[df["group"] == group_a]
    row_b = df.loc[df["group"] == group_b]
    if row_a.empty or row_b.empty:
        raise ValueError(f"Could not find '{group_a}' or '{group_b}' in DataFrame.")

    a, b = row_a.iloc[0], row_b.iloc[0]
    x1, n1 = int(a["screened_n"]), int(a["n_eligible"])
    x2, n2 = int(b["screened_n"]), int(b["n_eligible"])

    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z_stat = (p1 - p2) / se_pool
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))

    se_diff = np.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
    diff_pts = (p1 - p2) * 100.0
    moe_pts = stats.norm.ppf(0.975) * se_diff * 100.0

    print(f"=== Two-Proportion z-Test: {group_a} vs. {group_b} ===")
    print(f"Difference: {diff_pts:+.2f} pts (95% CI: [{diff_pts - moe_pts:+.2f}, {diff_pts + moe_pts:+.2f}])")
    print(f"z = {z_stat:.3f}, two-sided p = {p_val:.4e}\n")


def chi_square_test(df, label):
    """Chi-square test of independence across all rows in df."""
    table = df[["screened_n", "unscreened_n"]].to_numpy()
    chi2, p_val, dof, _ = stats.chi2_contingency(table)
    print(f"=== Chi-Square Test: {label} ===")
    print(f"chi2 = {chi2:.3f}, df = {dof}, p = {p_val:.4e}\n")


def main():
    state_df = add_95_ci(load_screening_csv(DATA_DIR / "state_screening.csv"))
    equity_df = add_95_ci(load_screening_csv(DATA_DIR / "subgroup_equity.csv"))

    print("=== State Screening + 95% CIs ===")
    print(state_df[["group", "screened_pct", "ci_low_pct", "ci_high_pct", "moe_pct"]].to_string(index=False))
    print()

    print("=== Subgroup Equity + 95% CIs ===")
    print(equity_df[["group", "screened_pct", "ci_low_pct", "ci_high_pct", "moe_pct"]].to_string(index=False))
    print()

    two_prop_z_test(state_df, "Massachusetts", "South Dakota")
    two_prop_z_test(state_df, "Illinois", "U.S. Average")
    two_prop_z_test(equity_df, "Public Insurance", "Uninsured")

    chi_square_test(state_df, "State Screening Distribution")
    chi_square_test(equity_df, "Subgroup Equity Distribution")


if __name__ == "__main__":
    main()
