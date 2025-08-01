# Necessary imports
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW
from torch.nn.functional import cross_entropy

# Load and preprocess the dataset
train_df = pd.read_csv('/kaggle/input/PES-ml-hack-link3/train.csv', encoding='cp1252')

# Initialize the BERT tokenizer and model for classification
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)

# Encode sentiment labels
label_encoder = LabelEncoder()
train_df['Sentiment'] = label_encoder.fit_transform(train_df['Sentiment'])

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(train_df['Utterance'], train_df['Sentiment'], test_size=0.2, random_state=42)

# Custom Dataset class for PyTorch
class SentimentDataset(Dataset):
    def _init_(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def _len_(self):
        return len(self.labels)

    def _getitem_(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        # Tokenize the input text
        inputs = tokenizer(text, padding='max_length', truncation=True, max_length=128, return_tensors="pt")
        # Create a dictionary of inputs and labels
        item = {key: val.squeeze() for key, val in inputs.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

# Create the train and validation datasets and dataloaders
train_dataset = SentimentDataset(X_train.tolist(), y_train.tolist())
val_dataset = SentimentDataset(X_val.tolist(), y_val.tolist())
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

# Set device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define optimizer
optimizer = AdamW(model.parameters(), lr=2e-5)

# Training and evaluation function
def train_epoch(model, data_loader, optimizer, device):
    model.train()
    total_loss = 0
    correct_predictions = 0
    
    for batch in data_loader:
        inputs = {key: val.to(device) for key, val in batch.items() if key != 'labels'}
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits
        loss = cross_entropy(logits, labels)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
        
    return total_loss / len(data_loader), correct_predictions / len(data_loader.dataset)

def eval_model(model, data_loader, device):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    
    with torch.no_grad():
        for batch in data_loader:
            inputs = {key: val.to(device) for key, val in batch.items() if key != 'labels'}
            labels = batch['labels'].to(device)
            
            outputs = model(**inputs)
            logits = outputs.logits
            loss = cross_entropy(logits, labels)
            
            total_loss += loss.item()
            correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
    
    return total_loss / len(data_loader), correct_predictions / len(data_loader.dataset)

# Training loop
epochs = 10
for epoch in range(epochs):
    print(f"Epoch {epoch + 1}/{epochs}")
    train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device)
    val_loss, val_accuracy = eval_model(model, val_loader, device)
    
    print(f"Train loss: {train_loss}, Train accuracy: {train_accuracy}")
    print(f"Validation loss: {val_loss}, Validation accuracy: {val_accuracy}")

# Load and preprocess test data
test_df = pd.read_csv('/kaggle/input/PES-ml-hack-link3/test.csv', encoding='cp1252')
test_texts = test_df['Utterance'].tolist()
test_dataset = SentimentDataset(test_texts, [0] * len(test_texts))  # Dummy labels for the test set
test_loader = DataLoader(test_dataset, batch_size=64)

# Generate predictions for the test set
model.eval()
all_preds = []
with torch.no_grad():
    for batch in test_loader:
        inputs = {key: val.to(device) for key, val in batch.items() if key != 'labels'}
        outputs = model(**inputs)
        logits = outputs.logits
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)

# Convert predictions to original labels
test_df['Sentiment_Predicted'] = label_encoder.inverse_transform(all_preds)

# Save predictions to a CSV file
submission_df = pd.DataFrame({
    'Sr No.': test_df['Sr No.'],
    'Emotion': test_df['Sentiment_Predicted']
})
submission_df.to_csv("submission.csv", index=False)

print("DONE")