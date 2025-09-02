import pandas as pd

# ==== Load CSV ====
df = pd.read_csv("onepixelblack_uncertainty_results_test_notfooled.csv")  # replace with your file path

# ==== Compute model-wide stats ====
metrics = ["ekl", "mi", "pv", "mp"]

for m in metrics:
    before_mean = df[f"{m}_before"].mean()
    after_mean = df[f"{m}_after"].mean()
    before_std = df[f"{m}_before"].std()
    after_std = df[f"{m}_after"].std()

    # Mean % Change using model-wide trend
    mean_change = ((after_mean - before_mean) / before_mean) * 100 if before_mean != 0 else float('nan')

    print(f"{m.upper()}:")
    print(f"  Before Mean: {before_mean:.6f}, After Mean: {after_mean:.6f}")
    print(f"  Before Std: {before_std:.6f}, After Std: {after_std:.6f}")
    print(f"  Mean % Change (Model-wide): {mean_change:.2f}%\n")
