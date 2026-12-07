"""
4_summary_sheet.py

Builds a multi-sheet summary workbook of Random Forest variable importances,
one sheet per timepoint

    Row 1:  Params varied: <N>
    Row 2:  DAY <N>                                   | Top 10
    Row 3:  Collagen | TGF | % diff                   | Collagen | TGF | % diff
            | Common collagen & TGF | Common all 3 | Final choice
    Row 4+: ranked parameter / importance pairs, descending

"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# --- Settings to edit -------------------------------------------------
random_seed = 1
n_trees = 500
model_type = "regression"          # "regression" or "classification"
input_file = "input_home_filtered.xlsx"
summary_file = "rf_results_summary.xlsx"

# Which timepoints to include, and the file each one comes from.
# Sheet order in the workbook follows this order.
day_files = {
    "Day 3": "day3.xlsx",
    "Day 7": "day7.xlsx",
}

# Outcome metrics: display name -> 0-indexed column in the day file
# AFTER the sample_num column has been dropped.
outcomes = {
    "aggrecan": 6,
    "TGF-B": 3,
    "% diff": 20,
}

top_n = 10                         # size of the "Top N" block
# -----------------------------------------------------------------------

np.random.seed(random_seed)


def load_and_clean_inputs(path):
    """Load the parameter matrix, drop sample_num and non-varying columns."""
    X_raw = pd.read_excel(path, header=None)
    X_raw = X_raw.iloc[:, 1:]                      # drop sample_num
    X_raw.columns = range(X_raw.shape[1])          # renumber after the drop

    variances = X_raw.var(axis=0, skipna=True)
    n_unique = X_raw.nunique(dropna=True)
    keep_mask = (variances > 0) & (n_unique > 1)

    kept_cols = X_raw.columns[keep_mask]
    removed_cols = X_raw.columns[~keep_mask]

    X_clean = X_raw.loc[:, keep_mask].copy()
    X_clean.columns = [f"X{c + 1}" for c in kept_cols]

    print(f"Kept {len(kept_cols)} of {X_raw.shape[1]} parameters "
          f"(dropped {len(removed_cols)}: {[c + 1 for c in removed_cols]})")

    return X_clean


def load_outputs(path):
    """Load a day file and drop its sample_num column."""
    output = pd.read_excel(path, header=None)
    output = output.iloc[:, 1:]
    output.columns = range(output.shape[1])
    return output


def importance_ranking(X, Y, seed=random_seed):
    """Fit a forest and return importances sorted descending."""
    if model_type == "classification":
        model = RandomForestClassifier(n_estimators=n_trees, random_state=seed)
        Y_fit = Y.astype("category").cat.codes
    else:
        model = RandomForestRegressor(n_estimators=n_trees, random_state=seed)
        Y_fit = Y

    model.fit(X, Y_fit)
    return pd.Series(model.feature_importances_,
                     index=X.columns).sort_values(ascending=False)


def build_sheet(day_label, rankings, n_params):
    """
    Assemble one sheet as a headerless DataFrame matching the manual layout.

    rankings: dict of {metric_name: Series of importances, descending}
    """
    metrics = list(rankings)
    top_sets = {m: list(rankings[m].index[:top_n]) for m in metrics}

    # Common sets, kept in the order they appear in the FIRST metric's
    # ranking so the column reads most- to least-important rather than
    # in arbitrary set order.
    first = metrics[0]
    common_two = [p for p in top_sets[first]
                  if p in set(top_sets[metrics[1]])] if len(metrics) > 1 else []
    common_all = [p for p in top_sets[first]
                  if all(p in set(top_sets[m]) for m in metrics[1:])]

    # Width: 2 cols per metric (param, importance), a spacer, then the
    # Top-N block (1 col per metric), 2 common columns, 1 final choice.
    n_rank_cols = 2 * len(metrics)
    spacer_col = n_rank_cols
    top_start = spacer_col + 1
    common_two_col = top_start + len(metrics)
    common_all_col = common_two_col + 1
    final_col = common_all_col + 1
    n_cols = final_col + 1

    n_rows = 3 + n_params
    sheet = pd.DataFrame(np.nan, index=range(n_rows), columns=range(n_cols),
                         dtype=object)

    # Row 0 -- parameter count
    sheet.iat[0, 0] = "Params varied:"
    sheet.iat[0, 1] = n_params

    # Row 1 -- day label and the Top-N banner
    sheet.iat[1, 0] = day_label.upper()
    sheet.iat[1, top_start] = f"Top {top_n}"

    # Row 2 -- column headers
    for i, m in enumerate(metrics):
        sheet.iat[2, 2 * i] = m
        sheet.iat[2, top_start + i] = m
    if len(metrics) > 1:
        sheet.iat[2, common_two_col] = f"Common {metrics[0].lower()} & {metrics[1]}"
    sheet.iat[2, common_all_col] = f"Common all {len(metrics)}"
    sheet.iat[2, final_col] = "Final choice"

    # Rows 3+ -- full ranked lists
    for i, m in enumerate(metrics):
        ranking = rankings[m]
        for r, (param, imp) in enumerate(ranking.items()):
            sheet.iat[3 + r, 2 * i] = param
            sheet.iat[3 + r, 2 * i + 1] = float(imp)

    # Top-N block
    for i, m in enumerate(metrics):
        for r, param in enumerate(top_sets[m]):
            sheet.iat[3 + r, top_start + i] = param

    # Common columns
    for r, param in enumerate(common_two):
        sheet.iat[3 + r, common_two_col] = param
    for r, param in enumerate(common_all):
        sheet.iat[3 + r, common_all_col] = param

    return sheet


def main():
    X_clean = load_and_clean_inputs(input_file)
    n_params = X_clean.shape[1]

    sheets = {}
    for day_label, path in day_files.items():
        print(f"\n--- {day_label} ({path}) ---")
        output = load_outputs(path)

        rankings = {}
        for metric, col_idx in outcomes.items():
            Y = output.iloc[:, col_idx]
            if Y.nunique() < 2:
                print(f"  Skipping {metric}: outcome is constant "
                      f"({Y.iloc[0]}) across all samples.")
                continue
            rankings[metric] = importance_ranking(X_clean, Y)
            top3 = ", ".join(rankings[metric].index[:3])
            print(f"  {metric}: top 3 = {top3}")

        if not rankings:
            print(f"  No usable metrics for {day_label}; sheet skipped.")
            continue

        sheets[day_label] = build_sheet(day_label, rankings, n_params)

    if not sheets:
        print("\nNothing to write -- no usable timepoints.")
        return

    with pd.ExcelWriter(summary_file, engine="openpyxl") as writer:
        for day_label, sheet in sheets.items():
            sheet.to_excel(writer, sheet_name=day_label,
                           index=False, header=False)

    print(f"\nWrote {len(sheets)} sheet(s) to '{summary_file}': "
          f"{', '.join(sheets)}")


if __name__ == "__main__":
    main()
