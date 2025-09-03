import pandas as pd
from sklearn.utils import resample

# Load dataset
df = pd.read_csv("sentiment140.csv", encoding='latin-1', header=None)
df.columns = ['sentiment', 'id', 'date', 'flag', 'user', 'text']

# Separate classes
df_negative = df[df['sentiment'] == 0]
df_positive = df[df['sentiment'] == 4]

# Define the number of samples you want per class
sample_size = 100000  # Change this to any number <= 800000

# Downsample
df_negative_sampled = resample(df_negative, replace=False, n_samples=sample_size, random_state=42)
df_positive_sampled = resample(df_positive, replace=False, n_samples=sample_size, random_state=42)

# Combine and shuffle
df_balanced = pd.concat([df_negative_sampled, df_positive_sampled])
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to file
df_balanced.to_csv("sentiment140_balanced_subset.csv", index=False, header=False, encoding='latin-1')

print("✅ Saved balanced subset to 'sentiment140_balanced_subset.csv'")
