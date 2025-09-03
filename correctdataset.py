import pandas as pd

df = pd.read_csv("E:\\8th sem\\Major project\\Chinmaya\\balanced_hasoc2019.csv", delimiter='\t', on_bad_lines='skip')
df.columns = df.columns.str.strip().str.replace('\ufeff', '')

print("Actual column names:")
for col in df.columns:
    print(f"'{col}'")
