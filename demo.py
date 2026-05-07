import pandas as pd

# Load your clinical data
clinical_df = pd.read_csv("clinical_annotations.tsv", sep="\t")

# Define risk classification
def categorize_risk(score):
    if score < 2:
        return "Low"
    elif score < 4:
        return "Medium"
    else:
        return "High"

# Apply categorization
clinical_df["Risk_Level"] = clinical_df["Score"].apply(categorize_risk)

# Split into groups
low_risk = clinical_df[clinical_df["Risk_Level"] == "Low"]
medium_risk = clinical_df[clinical_df["Risk_Level"] == "Medium"]
high_risk = clinical_df[clinical_df["Risk_Level"] == "High"]

# Save into TXT files
low_risk.to_csv("low_risk_patients.txt", sep="\t", index=False)
medium_risk.to_csv("medium_risk_patients.txt", sep="\t", index=False)
high_risk.to_csv("high_risk_patients.txt", sep="\t", index=False)
