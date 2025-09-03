import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Optional: limit dataset for faster testing (set to False for full dataset)
LIMIT_DATA = True
FRACTION = 0.1

# Load the dataset
df = pd.read_csv("E:\\8th sem\\Major project\\Chinmaya\\sentiment140_balanced_with_headers.csv")
df['sentiment'] = df['sentiment'].map({0: 0, 4: 1})  # 0 = negative, 1 = positive

# Limit dataset for faster experimentation
if LIMIT_DATA:
    df = df.sample(frac=FRACTION, random_state=42).reset_index(drop=True)

# Split into train/test
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'], df['sentiment'], test_size=0.2, random_state=42
)

# Load tokenizer and model
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# Tokenize
train_encodings = tokenizer(list(train_texts), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(test_texts), truncation=True, padding=True, max_length=128)

# Prepare dataset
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

# Training args
training_args = TrainingArguments(
    output_dir="./distilbert_sentiment_model",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    logging_dir="./logs",
    logging_steps=10
)

# Trainer setup
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# Train the model
trainer.train()

# Predict
predictions = trainer.predict(test_dataset)
preds = torch.argmax(torch.tensor(predictions.predictions), dim=1)

# Accuracy
acc = accuracy_score(test_labels, preds)
print(f"\n✅ Final Accuracy: {acc:.4f}")

# ==========================
# 📊 Confusion Matrix
# ==========================
cm = confusion_matrix(test_labels, preds)
labels = ['Negative', 'Positive']
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ==========================
# 📈 Bar Graph of Predictions
# ==========================
# Count of predicted labels
pred_counts = pd.Series(preds.numpy()).value_counts().sort_index()
actual_counts = pd.Series(test_labels.values).value_counts().sort_index()

# Plotting
plt.figure(figsize=(8, 4))
bar_width = 0.35
index = [0, 1]
plt.bar(index, actual_counts, bar_width, label='Actual', color='skyblue')
plt.bar([i + bar_width for i in index], pred_counts, bar_width, label='Predicted', color='salmon')

plt.xlabel('Sentiment Class')
plt.ylabel('Count')
plt.title('Actual vs Predicted Sentiment Counts')
plt.xticks([i + bar_width / 2 for i in index], ['Negative', 'Positive'])
plt.legend()
plt.tight_layout()
plt.show()

# ==========================
# 📝 Classification Report
# ==========================
print("\n📃 Classification Report:")
print(classification_report(test_labels, preds, target_names=labels))

# ==========================
# 💾 Save Fine-Tuned Model & Tokenizer
# ==========================
model_dir = "./distilbert_sentiment_model"

print("\n💾 Saving model and tokenizer...")
model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)
print(f"✅ Model saved to {model_dir}")
