# -*- coding: utf-8 -*-
"""
Created on Wed Aug 26 13:04:19 2026

@author: mmunip

Random Forest sensitivity analysis for the ABM. 

For each biomarker of interest, fits a Random Forest relating the sampled
input parameters (X) to that outcome (Y) at a given timepoint.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# --- Settings to edit -------------------------------------------------
random_seed = 1
n_trees = 500
input_file = "input_home_filtered.xlsx" # cleaned/filtered input file
#output_file = "day3.xlsx" # output file for the timepoint to run RF on
day_files = {
    "day1": "day1.xlsx",
    "day2": "day2.xlsx",
    "day3": "day3.xlsx",
    "day7": "day7.xlsx",
}
model_type = "regression" 
top_n_plot = 10

# -----------------------------------------------------------------------

np.random.seed(random_seed)

def load_and_clean_inputs(path):
    """
    Load the input parameter matrix and drop any zero-variance columns
    (parameters that never varied, e.g. those marked "don't vary" upstream,
    or that happened to sample a constant value).
 
    Returns:
        X_clean   -- DataFrame of only the varying parameters
        X_raw     -- DataFrame of all parameters, unfiltered
        kept_cols -- original column numbers that were kept (for labeling)
    """
    X_raw = pd.read_excel(path, header=None)
    
    X_raw = X_raw.iloc[:, 1:]          # drop sample_num
    X_raw.columns = range(X_raw.shape[1])   # renumber so X-labels are correct
 
    variances = X_raw.var(axis=0, skipna=True)
    n_unique = X_raw.nunique(dropna=True)

    nonzero_var_mask = (variances > 0) & (n_unique > 1)
 
    kept_cols = X_raw.columns[nonzero_var_mask]
    removed_cols = X_raw.columns[~nonzero_var_mask]
 
    X_clean = X_raw.loc[:, nonzero_var_mask]
 
    # 1-indexed labels (matching R's paste("X", kept_indices) convention),
    # used to name columns / label importance plots.
    kept_labels = [f"X{c + 1}" for c in kept_cols]
 
    print(f"Kept {len(kept_cols)} of {X_raw.shape[1]} parameters "
          f"(dropped {len(removed_cols)} zero-variance columns: "
          f"{[c + 1 for c in removed_cols]})")
 
    X_clean = X_clean.copy()
    X_clean.columns = kept_labels
 
    return X_clean, X_raw, kept_labels

def plot_correlation_heatmap(X_clean, out_path="correlation_heatmap.png"):
    """
    Produces a correlation matrix, reordered so that similarly-correlated 
    parameters are grouped together (via hierarchical clustering), 
    and rendered as a heatmap.
    """
    corr = X_clean.corr()
    
    nan_mask = corr.isna()
    print("total NaN cells in corr:", nan_mask.values.sum())
    
    bad_cols = corr.columns[nan_mask.any()]
    print("columns involved:", list(bad_cols))
    
    print("\nper-column diagnostics:")
    print(pd.DataFrame({
        "n_nan":    X_clean[bad_cols].isna().sum(),
        "n_unique": X_clean[bad_cols].nunique(),
        "var":      X_clean[bad_cols].var(),
        "dtype":    X_clean[bad_cols].dtypes,
    }))
    
    print("\nany inf:", np.isinf(X_clean.select_dtypes("number")).values.any())
    print("non-numeric columns:", list(X_clean.select_dtypes(exclude="number").columns))
 
    # Hierarchical clustering on the correlation matrix to determine a
    # reordering of columns
    link = linkage(corr, method="average")
    dendro = dendrogram(link, no_plot=True, labels=corr.columns.tolist())
    ordered_cols = dendro["ivl"]
    corr_reordered = corr.loc[ordered_cols, ordered_cols]
 
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_reordered, cmap="RdBu_r", center=0, square=True,
                xticklabels=True, yticklabels=True)
    plt.title("Parameter correlation matrix (hierarchically clustered)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved correlation heatmap to '{out_path}'.")

def run_rf(X, Y, y_name, model_type=model_type,
                                n_trees=n_trees, seed=random_seed):
    """
    Fits a Random Forest relating parameters X to outcome Y, prints/returns
    variable importances, and saves a horizontal bar chart of them.
    """
    if model_type == "classification":
        model = RandomForestClassifier(n_estimators=n_trees, random_state=seed)
        Y_fit = Y.astype("category").cat.codes
    else:
        model = RandomForestRegressor(n_estimators=n_trees, random_state=seed)
        Y_fit = Y
 
    model.fit(X, Y_fit)
 
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)
 
    print(f"\nVariable importance for {y_name}:")
    print(importances)
 
    # Plot top N, most important at the top
    to_plot = importances.head(top_n_plot)
    
    plt.figure(figsize=(6, max(4, 0.25 * len(to_plot))))
    to_plot.sort_values().plot(kind="barh", color="#882255")
    plt.xlabel("Mean decrease in impurity")
    plt.title(f"Variable importance (top {len(to_plot)}): {y_name}")
    plt.tight_layout()
    out_path = f"varimp_{y_name}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved variable importance plot to '{out_path}'.")
 
    return model, importances

def plot_importance_heatmap(importance_by_day, y_name,
                            out_path=None, normalize_rows=False):
    """
    importance_by_day: dict of {day_label: pd.Series of importances indexed by X-label}
    Rows = days (in dict order), columns = parameters sorted by parameter number.
    """
    mat = pd.DataFrame(importance_by_day).T          # rows = days, cols = params
    mat = mat.reindex(index=list(importance_by_day))  # preserve day order

    # sort columns numerically by the X-number, not lexicographically
    # ("X10" would otherwise land between "X1" and "X2")
    mat = mat[sorted(mat.columns, key=lambda c: int(c[1:]))]

    if normalize_rows:
        mat = mat.div(mat.max(axis=1), axis=0)

    plt.figure(figsize=(max(10, 0.22 * mat.shape[1]), max(3, 0.5 * mat.shape[0])))
    sns.heatmap(mat, cmap="viridis", cbar_kws={"label": "MDI importance"},
                xticklabels=True, yticklabels=True, linewidths=0.3)
    plt.xlabel("Parameter")
    plt.ylabel("Timepoint")
    plt.title(f"Variable importance over time: {y_name}")
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    out_path = out_path or f"importance_heatmap_{y_name}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved importance heatmap to '{out_path}'.")

    return mat
# %%
def main():
    # --- Load and clean inputs -------------------------------------------
    X_clean, X_raw, kept_labels = load_and_clean_inputs(input_file)
 
    # --- Correlation plot on cleaned data ---------------------------------
    plot_correlation_heatmap(X_clean)
 
    outcomes = {
        "aggrecan":            7,
        "TGF-B":               4,
        "pct_differentiation": 21,
    }
    
    # {outcome: {day: importances}}
    all_importances = {name: {} for name in outcomes}

    for day_label, path in day_files.items():
        output = pd.read_excel(path, header=None)
        output = output.iloc[:, 1:]                   # drop sample_num
        output.columns = range(output.shape[1])

        for y_name, col_idx in outcomes.items():
            Y = output.iloc[:, col_idx]
            if Y.nunique() < 2:
                print(f"Skipping {y_name} at {day_label}: constant outcome.")
                continue
            _, importances = run_rf(X_clean, Y, f"{y_name}_{day_label}")
            all_importances[y_name][day_label] = importances

    for y_name, by_day in all_importances.items():
        if by_day:
            plot_importance_heatmap(by_day, y_name)
        else:
            print(f"No usable timepoints for {y_name}; no heatmap written.")
 
 
if __name__ == "__main__":
    main()
    