import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch
import time

def train_cuad_classifier():
    """
    Trains a clause classification model on the CUAD dataset.
    Uses a smaller subset of data and fewer epochs for faster training.
    """
    print("Starting training with optimized settings for faster completion...")
    start_time = time.time()
    
    # Load the preprocessed CUAD dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'cuad', 'cuad_clauses.csv')
    df = pd.read_csv(data_path)
    
    # Take a smaller subset (5%) of the data for faster training
    df = df.sample(frac=0.05, random_state=42)
    print(f"Using {len(df)} samples for training (5% of full dataset)")
    
    # Print label distribution
    print("Label distribution:")
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        if count > 5:  # Only show labels with more than 5 examples
            print(f"  {label}: {count}")
    
    # Encode the labels
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    print(f"Total number of unique labels: {len(label_encoder.classes_)}")

    # Split the dataset into training and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['clause_text'].tolist(),
        df['label_encoded'].tolist(),
        test_size=0.2,
        random_state=42
    )
    
    print(f"Training samples: {len(train_texts)}, Validation samples: {len(val_texts)}")

    # Load the tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    # Tokenize the texts with reduced max length
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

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

    # Set up the training arguments with minimal training
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=1,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        warmup_steps=20,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        save_steps=50,
        # Remove evaluation_strategy and eval_steps
        load_best_model_at_end=False,
        save_total_limit=1,  # Only keep the best model
    )

    # Create the trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # Train the model
    print("Starting training...")
    trainer.train()
    print("Training completed!")

    # Save the model and tokenizer
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'cuad_clause_classifier_bert')
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    # Save the label encoder
    import joblib
    joblib.dump(label_encoder, os.path.join(model_dir, 'label_encoder.pkl'))

    end_time = time.time()
    training_time = end_time - start_time
    print(f"Model trained and saved to {model_dir}")
    print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    
    # Save the label mapping for reference
    label_mapping = {i: label for i, label in enumerate(label_encoder.classes_)}
    with open(os.path.join(model_dir, 'label_mapping.txt'), 'w') as f:
        for idx, label in label_mapping.items():
            f.write(f"{idx}: {label}\n")
    print(f"Label mapping saved to {os.path.join(model_dir, 'label_mapping.txt')}")

if __name__ == '__main__':
    train_cuad_classifier()