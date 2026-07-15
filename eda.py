import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("titanic.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical Summary
print("\nSummary Statistics:")
print(df.describe())

# Survival Count Plot
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["Age"].dropna(), bins=20)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

print("EDA Completed Successfully!")