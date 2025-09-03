import os
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

# Disable GPU if needed
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Load HASOC 2019 dataset
df = pd.read_csv("E:/8th sem/Major project/Chinmaya/balanced_hasoc2019.csv")

# Print column names to verify
print("Columns:", df.columns)

# Map labels from task1 column
df['label'] = df['task_1'].map({'NOT': 0, 'HOF': 1})  # NOT = 0, HOF = 1

# Split data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# Load tokenizer
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

# Tokenize
train_encodings = tokenizer(list(train_texts), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(test_texts), truncation=True, padding=True, max_length=128)

# Prepare Hugging Face Datasets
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

# Load model
model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=2)

# Training arguments
training_args = TrainingArguments(
    output_dir="E:/8th sem/Major project/Chinmaya/roberta_hasoc_finetuned",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    logging_dir="E:/8th sem/Major project/Chinmaya/logs",
    logging_steps=10,
    save_strategy="epoch"
)

# Trainer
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
print(f"\n✅ HASOC Fine-tuned Accuracy (RoBERTa): {acc:.4f}")

# Save the final model
trainer.save_model("E:/8th sem/Major project/Chinmaya/roberta_hasoc_finetuned")
tokenizer.save_pretrained("E:/8th sem/Major project/Chinmaya/roberta_hasoc_finetuned")

print("✅ Model and tokenizer saved successfully.")
