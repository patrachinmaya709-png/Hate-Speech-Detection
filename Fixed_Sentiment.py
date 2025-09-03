import pandas as pd

# Load the CSV file (without header)
df = pd.read_csv("sentiment140_balanced_subset.csv", header=None, encoding='latin-1')

# Assign column names
df.columns = ['sentiment', 'id', 'date', 'query', 'user', 'text']

# Display the first few rows to verify
print(df.head())
# Save the DataFrame with headers to a new CSV file
df.to_csv("sentiment140_balanced_with_headers.csv", index=False, encoding='utf-8')
