import os
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

# Optional: Disable GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Load HASOC 2019 dataset
df = pd.read_csv("E:/8th sem/Major project/Chinmaya/balanced_hasoc2019.csv")
print("Columns:", df.columns)

# Map task1 labels
df['label'] = df['task_1'].map({'NOT': 0, 'HOF': 1})

# Train-test split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# Load tokenizer and model from saved directory
model_path = "./distilbert_sentiment_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

# Tokenize
train_encodings = tokenizer(list(train_texts), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(test_texts), truncation=True, padding=True, max_length=128)

# Create Hugging Face datasets
train_dataset = Dataset.from_dict({
    'input_ids': train_encodings['input_ids'],
    'attention_mask': train_encodings['attention_mask'],
    'labels': list(train_labels)
})
test_dataset = Dataset.from_dict({
    'input_ids': test_encodings['input_ids'],
    'attention_mask': test_encodings['attention_mask'],
    'labels': list(test_labels)
})

# Training configuration
training_args = TrainingArguments(
    output_dir="./distilbert_hasoc_finetuned",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch"
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# Train the model
trainer.train()

# Evaluate
predictions = trainer.predict(test_dataset)
preds = torch.argmax(torch.tensor(predictions.predictions), dim=1)
acc = accuracy_score(test_labels, preds)
print(f"\n✅ HASOC Accuracy with Fine-Tuned DistilBERT: {acc:.4f}")

# ================================
# 📊 Confusion Matrix
# ================================
cm = confusion_matrix(test_labels, preds)
labels = ['NOT (0)', 'HOF (1)']
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ================================
# 📈 Bar Graph: Actual vs Predicted
# ================================
pred_counts = pd.Series(preds.numpy()).value_counts().sort_index()
actual_counts = pd.Series(test_labels.values).value_counts().sort_index()

plt.figure(figsize=(8, 4))
bar_width = 0.35
index = [0, 1]
plt.bar(index, actual_counts, bar_width, label='Actual', color='skyblue')
plt.bar([i + bar_width for i in index], pred_counts, bar_width, label='Predicted', color='salmon')

plt.xlabel('Label')
plt.ylabel('Count')
plt.title('Actual vs Predicted Labels')
plt.xticks([i + bar_width / 2 for i in index], ['NOT (0)', 'HOF (1)'])
plt.legend()
plt.tight_layout()
plt.show()

# ================================
# 📝 Classification Report
# ================================
print("\n📃 Classification Report:")
print(classification_report(test_labels, preds, target_names=['NOT', 'HOF']))

# ================================
# 💾 Save the final model
# ================================
trainer.save_model("./distilbert_hasoc_finetuned")
tokenizer.save_pretrained("./distilbert_hasoc_finetuned")
print("✅ Final model and tokenizer saved successfully.")
