import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import tkinter as tk
from tkinter import messagebox

# ✅ Local model path (make sure it contains config.json, pytorch_model.bin, etc.)
model_path = r"E:\\8th sem\\Major project\\Chinmaya\\distilbert_hasoc_finetuned"

# ✅ Load tokenizer and model from local directory
tokenizer = DistilBertTokenizer.from_pretrained(model_path, local_files_only=True)
model =DistilBertForSequenceClassification .from_pretrained(model_path, local_files_only=True)

# ✅ Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ✅ Class labels (update based on how your model was trained)
labels = ["Normal Speech", "Offensive Language", "Hate Speech"]

# ✅ Function to classify user input
def classify_speech(input_text):
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=-1).item()

    return labels[predicted_class_id]

# ✅ GUI logic
def on_classify():
    user_input = text_entry.get("1.0", tk.END).strip()
    if not user_input:
        messagebox.showwarning("Input Error", "Please enter some text to classify.")
        return

    result = classify_speech(user_input)
    result_label.config(text=f"Predicted Speech Type: {result}")

# ✅ Build the GUI
window = tk.Tk()
window.title("Hate Speech Classifier")
window.geometry("500x300")

tk.Label(window, text="Enter your speech:", font=("Arial", 12)).pack(pady=5)
text_entry = tk.Text(window, height=5, width=60)
text_entry.pack(pady=5)

tk.Button(window, text="Classify", command=on_classify, font=("Arial", 12)).pack(pady=10)

result_label = tk.Label(window, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=10)

# ✅ Run the app
window.mainloop()
