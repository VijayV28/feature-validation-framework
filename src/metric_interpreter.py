import numpy as np


def interpret_missing(value):
    if value == 0:
        return "Complete data. No action needed."
    elif 0 < value <= 5:
        return "Minor missingness. Safe for simple imputation (mean/median/mode)."
    elif 5 < value <= 30:
        return "Moderate missingness. Needs predictive imputation (KNN, iterative)."
    elif 30 < value <= 50:
        return (
            "High missingness. Create a 'Missing' indicator column; impute carefully."
        )
    elif value > 50:
        return "Severe missingness. Highly sparse; strong candidate to drop feature."
    return "Unknown"


def interpret_unique(value, total_rows):
    if value == 1:
        return "Constant feature. Zero variance. Drop feature."
    elif value == 2:
        return "Binary feature. Map to 0/1 or boolean."
    elif 2 < value <= 15:
        return "Low cardinality. Ideal for One-Hot Encoding."
    elif 15 < value < total_rows:
        return "High cardinality. Requires Target Encoding or Embeddings."
    elif value == total_rows:
        return "Unique Identifier. 100% distinct (e.g., IDs). Drop before modeling."
    return "Unknown"


def interpret_skewness(value):
    if value < -1.0:
        return "Highly Left-Skewed. Long left tail. Apply power/exponential transform."
    elif -1.0 <= value < -0.5:
        return (
            "Moderately Left-Skewed. Slight left tail. May not require transformation."
        )
    elif -0.5 <= value <= 0.5:
        return "Approximately Symmetrical. Normal-like. Safe for standard algorithms."
    elif 0.5 < value <= 1.0:
        return "Moderately Right-Skewed. Slight right tail. May not require transformation."
    elif value > 1.0:
        return (
            "Highly Right-Skewed. Long right tail. Apply Log or Square Root transform."
        )
    return "Unknown"


def interpret_variance(value):
    if value == 0:
        return "Constant. No spread. Drop feature."
    elif value > 0:
        return "Scale-dependent spread. Cannot be interpreted in isolation. Standardize data (Z-score) before using in distance-based ML."
    return "Unknown"


def interpret_cv(value):
    if value < 10:
        return "Low relative variance. Highly stable feature."
    elif 10 <= value <= 100:
        return "Moderate/High relative variance. Normal spread of data."
    elif value > 100:
        return "Extremely high variance. Highly volatile; usually implies extreme outliers."
    return "Unknown"


def interpret_zero_inflation(value):
    if value == 0:
        return "No zero inflation. Standard continuous distribution."
    elif 0 < value <= 10:
        return "Minor zero presence. Normal for many real-world metrics."
    elif 10 < value <= 50:
        return "Moderate zero inflation. Standard regression may struggle slightly."
    elif value > 50:
        return "Highly zero-inflated. Sparse data. Split into Binary (Is_Zero) + Continuous."
    return "Unknown"


def interpret_entropy(value, unique_count):
    # Normalize Entropy
    # Max possible entropy is log2(K) where K is number of unique categories
    if unique_count <= 1:
        norm_val = 0
    else:
        norm_val = value / np.log2(unique_count)

    if norm_val == 0:
        return "Zero information. Only one category exists. Drop feature."
    elif 0 < norm_val < 0.5:
        return "Low diversity. Highly predictable; dominated by 1 or 2 categories."
    elif 0.5 <= norm_val < 0.9:
        return (
            "Moderate diversity. Good mix of categories. Strong predictive potential."
        )
    elif norm_val >= 0.9:
        return "High diversity / Uniform. Categories are almost equally distributed."
    return "Unknown"


def interpret_dominance(value):
    if value == 100:
        return "Constant feature. Only one value exists. Drop feature."
    elif 95 <= value < 100:
        return "Quasi-constant / Highly imbalanced. Almost constant. High risk of overfitting; consider dropping."
    elif 50 <= value < 95:
        return "Majority class present. Clear dominant category, but minority classes exist."
    elif value < 50:
        return "No majority class. Well-balanced categorical distribution."
    return "Unknown"


def interpret_outliers(value):
    if value == 0:
        return "No extreme values. Clean distribution."
    elif 0 < value <= 5:
        return "Normal outlier rate. Expected in standard distributions. Safe to keep."
    elif 5 < value <= 15:
        return "Moderate outliers. Investigate for data entry errors or natural heavy tails."
    elif value > 15:
        return "Severe outliers. Highly skewed. Requires robust scaling or capping (Winsorization)."
    return "Unknown"


def interpret_gap(value):
    if value is False or value == 0:
        return "Continuous sequence. Ordering is perfectly intact."
    elif value is True or value > 0:
        return "Broken sequence / Gaps exist. Investigate for system downtime, missing records, or censored data."
    return "Unknown"


def interpret_all_results(results, total_rows):
    """
    Takes the output dictionary from `univariate_analysis` and substitutes
    values for interpretations mapped from standard framework rules.
    """
    interpreted_results = {}

    for col, metrics in results.items():
        col_interp = {}
        for key, val in metrics.items():
            # If the value is None or missing, pass it straight through as 'None' string
            if val is None or (isinstance(val, str) and "N/A" in val):
                col_interp[key] = "None" if val is None else val
                continue

            # Pass uninterpretable metadata straight through
            if key in ["Name", "Data Type", "Outliers Count"]:
                col_interp[key] = val
                continue

            # Switchboard for interpreting core metrics
            if key == "Missing %":
                col_interp[key] = interpret_missing(val)
            elif key == "Unique Count":
                col_interp[key] = interpret_unique(val, total_rows)
            elif key == "Skewness":
                col_interp[key] = interpret_skewness(val)
            elif key == "Variance":
                col_interp[key] = interpret_variance(val)
            elif key == "CV %":
                col_interp[key] = interpret_cv(val)
            elif key == "Zero Inflation %":
                col_interp[key] = interpret_zero_inflation(val)
            elif key == "Entropy":
                unique_count = metrics.get("Unique Count", 1)
                col_interp[key] = interpret_entropy(val, unique_count)
            elif key == "Dominance %":
                col_interp[key] = interpret_dominance(val)
            elif key == "Outliers %":
                col_interp[key] = interpret_outliers(val)
            elif key == "Gap Analysis (Broken)":
                col_interp[key] = interpret_gap(val)
            else:
                col_interp[key] = val

        interpreted_results[col] = col_interp

    return interpreted_results
