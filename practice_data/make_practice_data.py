"""
One-off script: generates two small, local practice datasets so the team can
dry-run both pipeline templates before the real competition data shows up.
Not needed on competition day — the real CSV replaces these.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes

cancer = load_breast_cancer(as_frame=True)
clf_df = cancer.frame.rename(columns={"target": "target"})
clf_df.to_csv("practice_data/classification_sample.csv", index=False)
print("Wrote practice_data/classification_sample.csv", clf_df.shape)

diabetes = load_diabetes(as_frame=True)
reg_df = diabetes.frame.rename(columns={"target": "target"})
reg_df.to_csv("practice_data/regression_sample.csv", index=False)
print("Wrote practice_data/regression_sample.csv", reg_df.shape)
