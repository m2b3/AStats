"""
Generates simulated datasets with KNOWN statistical properties.
Used as ground-truth inputs for evaluating the AStats agent.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 300

df = pd.DataFrame({
    # Normal: should pass normality test → parametric tests valid
    "score_normal":    np.random.normal(loc=50, scale=10, size=N),
    # Skewed: should fail normality → non-parametric tests needed
    "score_skewed":    np.random.exponential(scale=5, size=N),
    # Group column for between-group comparisons
    "group":           np.random.choice(["control", "treatment"], size=N),
    # Categorical variable
    "category":        np.random.choice(["A", "B", "C"], size=N),
    # Age with some missing values
    "age":             np.random.randint(18, 70, size=N).astype(float),
})

# Inject missing values
df.loc[np.random.choice(df.index, 15), "age"] = np.nan

df.to_csv("sample_dataset.csv", index=False)

print("sample_dataset.csv created.")
print("\nKnown ground-truth properties:")
print("  score_normal  → NORMAL    → use t-test / ANOVA")
print("  score_skewed  → NON-NORMAL → use Mann-Whitney / Kruskal-Wallis")
print("  group         → categorical (2 levels) → suitable grouping variable")
print("  age           → continuous with 15 missing values")