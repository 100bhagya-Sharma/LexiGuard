import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch

def train_cuad_classifier():
    """
    Trains a clause classification model on the CUAD dataset.
    """
    # Load the preprocessed CUAD dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'cuad', 'cuad_clauses.csv')
    df = pd.read_csv(data_path)

    # Encode the labels
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])

    # Split the dataset into training and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['clause_text'].tolist(),
        df['label_encoded'].tolist(),
        test_size=0.2,
        random_state=42
    )

    # Load the tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    # Tokenize the texts
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512)

    # Create a custom dataset class
    class ClauseDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.labels)

    train_dataset = ClauseDataset(train_encodings, train_labels)
    val_dataset = ClauseDataset(val_encodings, val_labels)

    # Load the model
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=len(label_encoder.classes_))

    # Set up the training arguments
    training_args = TrainingArguments(
        output_dir='./results',          # output directory
        num_train_epochs=3,              # total number of training epochs
        per_device_train_batch_size=8,  # batch size per device during training
        per_device_eval_batch_size=8,   # batch size for evaluation
        warmup_steps=500,                # number of warmup steps for learning rate scheduler
        weight_decay=0.01,               # strength of weight decay
        logging_dir='./logs',            # directory for storing logs
        logging_steps=10,
    )

    # Create the trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # Train the model
    trainer.train()

    # Save the model and tokenizer
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'cuad_clause_classifier_bert')
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    # Save the label encoder
    import joblib
    joblib.dump(label_encoder, os.path.join(model_dir, 'label_encoder.pkl'))

    print(f"Model trained and saved to {model_dir}")

if __name__ == '__main__':
    train_cuad_classifier()