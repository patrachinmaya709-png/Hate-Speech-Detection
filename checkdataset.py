import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import csv

# Path to your dataset
file_path = "E:\\8th sem\\Major project\\Chinmaya\\balanced_hasoc2019.csv"

# Try reading the CSV file safely
try:
    df = pd.read_csv(file_path, encoding='utf-8', on_bad_lines='skip')  # Skip bad lines
    print("✅ File loaded successfully!\n")
except Exception as e:
    print("❌ Error reading the file:", e)
    exit()

# Show the first few rows (optional)
print("📄 Preview of dataset:")
print(df.head())

# List column names to identify the target column
print("\n📌 Columns in the dataset:")
print(df.columns)

# Replace 'TargetColumn' below with the actual target/label column name
target_column = 'Label'  # <-- Change this to your actual label column name

# Check if the column exists
if target_column not in df.columns:
    print(f"\n❌ Column '{target_column}' not found in dataset.")
else:
    # Show class distribution
    print(f"\n📊 Class distribution in '{target_column}':")
    print(df[target_column].value_counts())
    print("\n📊 Percentage distribution:")
    print(df[target_column].value_counts(normalize=True) * 100)

    # Optional: Visualize it
    sns.countplot(x=target_column, data=df)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
# Print value counts for task_1
print("\n📊 Class distribution in 'task_1':")
print(df['task_1'].value_counts())

print("\n📊 Percentage distribution:")
print(df['task_1'].value_counts(normalize=True) * 100)

