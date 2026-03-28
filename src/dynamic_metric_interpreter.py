import json
import os
import numpy as np


def evaluate_condition(condition_str, context):
    try:
        # Evaluate the string using the mapped context variables
        return eval(condition_str, {}, context)
    except Exception as e:
        return False


def interpret_all_results_from_config(results, total_rows, config_path):
    """
    Dynamically loads the interpretation matrix from JSON and applies the rules.
    """
    try:
        with open(config_path, "r") as f:
            config_data = json.load(f)
            config = config_data.get("metric_interpretation_matrix", {})
    except FileNotFoundError:
        return {"Error": f"Config file not found at {config_path}"}

    interpreted_results = {}

    for col, metrics in results.items():
        col_interp = {}
        for key, val in metrics.items():
            # Pass uninterpretable metadata straight through
            if key in ["Name", "Data Type", "Outliers Count"]:
                col_interp[key] = val
                continue

            # If the value is explicitly None or missing
            if val is None or (isinstance(val, str) and "N/A" in val):
                col_interp[key] = "None" if val is None else val
                continue

            if key not in config:
                # If no config rule exists, leave the raw value
                col_interp[key] = val
                continue

            # 1. Setup execution context for eval()
            context = {
                "value": val,
                "total_rows": total_rows,
                "true": True,  # Handle JSON lowercase booleans matching to python
                "false": False,  # Handle JSON lowercase booleans matching to python
                "mean": 1,  # Default generic fallback for eval() variables to prevent NameErrors
            }

            # Special case patching
            if key == "CV %":
                # JSON checks for 'mean == 0'. If 'CV %' wasn't skipped earlier due to None, mean was standard
                context["mean"] = 1

            if key == "Entropy":
                unique_count = metrics.get("Unique Count", 1)
                if unique_count <= 1:
                    context["value"] = 0
                else:
                    context["value"] = val / np.log2(unique_count)

            # 2. Iterate through ordered conditions and match
            matched = False
            for rule in config[key]:
                if evaluate_condition(rule["condition"], context):
                    col_interp[key] = f"{rule['interpretation']}. {rule['action']}"
                    matched = True
                    break

            if not matched:
                col_interp[key] = "Unknown / Out of bounds."

        interpreted_results[col] = col_interp

    return interpreted_results
