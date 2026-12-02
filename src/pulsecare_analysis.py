
# PulseCare Health Monitoring Data Analysis
# Lesson 6 Individual Assignment

import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Load the dataset
# --------------------------------------------------

# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_FILE = BASE_DIR / "data" / "Synthetic_patient-HealthCare-Monitoring_dataset.csv"

# Output folder
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Read CSV file
df = pd.read_csv(DATA_FILE)

print("========== TASK 1: DATASET OVERVIEW ==========")

# Display first five rows
print("\nFirst five rows:")
print(df.head())

# Display number of rows and columns
print("\nDataset shape:")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Check missing values
print("\nMissing values in each column:")
print(df.isnull().sum())


# --------------------------------------------------
# 2. Filter important health alerts
# --------------------------------------------------

print("\n========== TASK 2: HEALTH ALERT ANALYSIS ==========")

# Patients with fall detection
fall_patients = df[df["Fall Detection"] == "Yes"]
print("\nPatients with Fall Detection = Yes:")
print("Total:", len(fall_patients))

# Patients with SpO2 below 90%
low_spo2 = df[df["SpO2 Level (%)"] < 90]
print("\nPatients with SpO2 below 90%:")
print("Total:", len(low_spo2))

# Patients with abnormal heart rate alert
abnormal_heart_rate = df[df["Heart Rate Alert"] == "ABNORMAL"]
print("\nPatients with abnormal Heart Rate Alert:")
print("Total:", len(abnormal_heart_rate))


# --------------------------------------------------
# 3. Group by predicted disease
# --------------------------------------------------

print("\n========== TASK 3: DISEASE ANALYSIS ==========")

# Calculate average heart rate and body temperature
disease_summary = df.groupby("Predicted Disease").agg(
    Average_Heart_Rate=("Heart Rate (bpm)", "mean"),
    Average_Body_Temperature=("Body Temperature (°C)", "mean"),
    Patient_Count=("Predicted Disease", "count")
).round(2)

print("\nAverage health measurements by predicted disease:")
print(disease_summary)


# --------------------------------------------------
# 4. Add Fever Status
# --------------------------------------------------

df["Fever_Status"] = df["Body Temperature (°C)"].apply(
    lambda temperature: "Fever" if temperature > 37.5 else "Normal"
)

print("\nFever status count:")
print(df["Fever_Status"].value_counts())

# Count patients in each predicted disease category
disease_counts = df["Predicted Disease"].value_counts()

print("\nPatient count by predicted disease:")
print(disease_counts)


# --------------------------------------------------
# 5. Test Cases and Validation
# --------------------------------------------------

print("\n========== TEST CASES AND VALIDATION ==========")

# Test 1: Check dataset dimensions
assert df.shape == (60000, 14)

# Test 2: Check missing-value columns
assert len(df.isnull().sum()) == 14

# Test 3: Check fall detection filter
assert (fall_patients["Fall Detection"] == "Yes").all()

# Test 4: Check SpO2 filter
assert (low_spo2["SpO2 Level (%)"] < 90).all()

# Test 5: Check abnormal heart-rate filter
assert (
    abnormal_heart_rate["Heart Rate Alert"] == "ABNORMAL"
).all()

# Test 6: Check fever classification
expected_fever = df["Body Temperature (°C)"].apply(
    lambda temperature: "Fever" if temperature > 37.5 else "Normal"
)

assert (df["Fever_Status"] == expected_fever).all()

# Test 7: Check disease counts
assert disease_counts.sum() == 60000

# Test 8: Check grouped patient counts
assert disease_summary["Patient_Count"].sum() == 60000

print("All 8 test cases passed successfully!")


# --------------------------------------------------
# 6. Save analysis results
# --------------------------------------------------

disease_summary.to_csv(
    OUTPUT_DIR / "disease_summary.csv"
)

df.to_csv(
    OUTPUT_DIR / "patient_data_with_fever_status.csv",
    index=False
)

print("\nAnalysis completed successfully!")
print("Output files saved in the outputs folder.")
