import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

# === File path to your CSV ===
file_path = "E:\\8th sem\\Major project\\Chinmaya\\hasoc2019_en_test-2919.csv"

# === Load the dataset ===
df = pd.read_csv(file_path, quoting=1, encoding='utf-8', on_bad_lines='skip')

print("✅ Dataset loaded successfully!")
print("📊 Class distribution BEFORE balancing:", Counter(df['task_1']))

# === Extract features and labels ===
texts = df['text']
labels = df['task_1']

# === Convert text to numerical features (TF-IDF) ===
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(texts)
y = labels

# === Apply SMOTE ===
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# === Create new DataFrame with balanced labels ===
balanced_df = pd.DataFrame(X_res.toarray(), columns=vectorizer.get_feature_names_out())
balanced_df['task_1'] = y_res

# === Now merge back with original text data ===
# We need to map TF-IDF features back to text (since SMOTE generates synthetic numeric data, not text)
# So instead, we'll just oversample the actual rows manually to preserve the structure
from imblearn.over_sampling import RandomOverSampler

ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(df, df['task_1'])

# ✅ Final balanced dataset with original structure
balanced_df_structured = X_resampled.copy()
balanced_df_structured['task_1'] = y_resampled

print("📊 Class distribution AFTER balancing:", Counter(balanced_df_structured['task_1']))

# === Save balanced dataset ===
balanced_df_structured.to_csv("E:\\8th sem\\Major project\\Chinmaya\\balanced_dataset.csv", index=False)
print("💾 Balanced dataset saved as 'balanced_dataset.csv'")
