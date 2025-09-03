import pandas as pd

# Try with tab delimiter
df = pd.read_csv("E:\\8th sem\\Major project\\Chinmaya\\balanced_hasoc2019.csv", delimiter="\t", on_bad_lines='skip')

# Print the first few rows and columns to inspect
print(df.head())
print("\nColumns:", df.columns.tolist())

