import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split

# Step 1: Load the dataset manually (replace with your actual path)
data = pd.read_csv('E:\\8th sem\\Major project\\Chinmaya\\balanced_dataset.csv')  # Replace with your actual CSV file path

# Step 2: Split the data into training and testing datasets
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)  # 80% train, 20% test

# Step 3: Convert the Pandas DataFrames to Hugging Face Datasets
train_dataset = Dataset.from_pandas(train_data)
test_dataset = Dataset.from_pandas(test_data)

# Step 4: Initialize the tokenizer for RoBERTa
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# Step 5: Define the preprocessing function
def preprocess_function(examples):
    return tokenizer(examples['text'], truncation=True, padding=True)

# Step 6: Apply preprocessing to the dataset
train_dataset = train_dataset.map(preprocess_function, batched=True)
test_dataset = test_dataset.map(preprocess_function, batched=True)

# Step 7: Load the pre-trained RoBERTa model
model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)

# Step 8: Define the training arguments
training_args = TrainingArguments(
    output_dir='./results',          # output directory
    evaluation_strategy="steps",     # Evaluate at regular intervals
    save_strategy="steps",           # Save checkpoints at regular intervals
    logging_dir='./logs',            # directory for storing logs
    logging_steps=500,               # Log every 500 steps
    save_steps=1000,                 # Save checkpoint every 1000 steps
    per_device_train_batch_size=8,   # Batch size for training
    per_device_eval_batch_size=8,    # Batch size for evaluation
    load_best_model_at_end=True,     # Load the best model at the end of training
    metric_for_best_model='accuracy',# Metric to monitor for the best model
    greater_is_better=True           # Ensure higher accuracy is better
)

# Step 9: Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Step 10: Start training
trainer.train()
