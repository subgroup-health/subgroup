import numpy as np
import pandas as pd
from scipy import stats

# -------------------------------------------------------------------
# 1. SAMPLE BENCHMARK DATA (Replace with raw CDC BRFSS / ALA CSV loads)
# -------------------------------------------------------------------
# Example: pd.read_csv("data/ala_state_of_lung_cancer_2026.csv")
# Below uses published benchmark rates paired with illustrative sample
# sizes (n) so all z-tests, chi-square tests, and CIs run out of the box.

state_data = pd.DataFrame({
    "group": ["Massachusetts (Top)", "U.S. Average", "Illinois", "South Dakota (Lowest)"],
    "screened_pct": [38.7, 24.4, 22.9, 13.5],
    "n_eligible": [1200, 15000, 1500, 600]
})
state_data["screened_n"] = (state_data["screened_pct"] / 100 * state_data["n_eligible"]).round().astype(int)
state_data["unscreened_n"] = state_data["n_eligible"] - state_data["screened_n"]

insurance_data = pd.DataFrame({
    "group": ["Medicare", "Medicaid Expansion", "Uninsured"],
    "screened_pct": [26.3, 18.0, 3.7],
    "n_eligible": [4500, 2200, 950]
})
insurance_data["screened_n"] = (insurance_data["screened_pct"] / 100 * insurance_data["n_eligible"]).round().astype(int)
insurance_data["unscreened_n"] = insurance_data["n_eligible"] - insurance_data["screened_n"]

age_data = pd.DataFrame({
    "group": ["Ages 50-54", "Ages 55-64", "Ages 65-80"],
    "screened_pct": [10.5, 22.0, 29.8],
    "n_eligible": [1800, 3800, 4200]
})
age_data["screened_n"] = (age_data["screened_pct"] / 100 * age_data["n_eligible"]).round().astype(int)
age_data["unscreened_n"] = age_data["n_eligible"] - age_data["screened_n"]


# -------------------------------------------------------------------
# 2. ONE-PROPORTION 95% CONFIDENCE INTERVALS
# -------------------------------------------------------------------
def add_95_ci(df):
    p = df["screened_n"] / df["n_eligible"]
    se = np.sqrt(p * (1 - p) / df["n_eligible"])
    z_crit = stats.norm.ppf(0.975)
    df = df.copy()
    df["ci_low_pct"] = ((p - z_crit * se) * 100).round(2)
    df["ci_high_pct"] = ((p + z_crit * se) * 100).round(2)
    df["margin_of_error"] = (z_crit * se * 100).round(2)
    return df

print("=== 95% CONFIDENCE INTERVALS: INSURANCE ===")
print(add_95_ci(insurance_data)[["group", "screened_pct", "ci_low_pct", "ci_high_pct", "margin_of_error"]])
print()


# -------------------------------------------------------------------
# 3. TWO-PROPORTION z-TEST (e.g., Medicare vs. Uninsured)
# -------------------------------------------------------------------
def two_prop_z_test(x1, n1, x2, n2, label1="Group 1", label2="Group 2"):
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z_stat = (p1 - p2) / se_pool
    p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Unpooled 95% CI for difference in proportions
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = (p1 - p2) * 100
    moe = stats.norm.ppf(0.975) * se_diff * 100

    print(f"=== TWO-PROPORTION z-TEST: {label1} vs. {label2} ===")
    print(f"Diff: {diff:.2f} percentage points (95% CI: [{diff - moe:.2f}, {diff + moe:.2f}])")
    print(f"z = {z_stat:.3f}, two-sided p = {p_val:.4e}\n")

med = insurance_data.iloc[0]
uni = insurance_data.iloc[2]
two_prop_z_test(med["screened_n"], med["n_eligible"], uni["screened_n"], uni["n_eligible"],
                "Medicare", "Uninsured")

ma = state_data.iloc[0]
sd = state_data.iloc[3]
two_prop_z_test(ma["screened_n"], ma["n_eligible"], sd["screened_n"], sd["n_eligible"],
                "Massachusetts", "South Dakota")


# -------------------------------------------------------------------
# 4. CHI-SQUARE TEST OF INDEPENDENCE (Stratified Contingency Tables)
# -------------------------------------------------------------------
def run_chi2(df, title):
    table = df[["screened_n", "unscreened_n"]].to_numpy()
    chi2, p_val, dof, _ = stats.chi2_contingency(table)
    print(f"=== CHI-SQUARE TEST: {title} ===")
    print(f"chi2 = {chi2:.3f}, df = {dof}, p = {p_val:.4e}\n")

run_chi2(insurance_data, "Screening Uptake vs. Insurance Status")
run_chi2(age_data, "Screening Uptake vs. Age Bracket")
