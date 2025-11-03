import os
import pandas as pd
from datasets import load_dataset

def download_and_preprocess_cuad():
    """
    Downloads the CUAD dataset, preprocesses it, and saves it to a CSV file.
    """
    # Create a directory to store the dataset
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cuad')
    os.makedirs(data_dir, exist_ok=True)

    # Load the CUAD dataset from Hugging Face
    dataset = load_dataset("theatticusproject/cuad-qa", revision="refs/convert/parquet")

    # Convert the dataset to a pandas DataFrame
    df = dataset['train'].to_pandas()

    # Extract the relevant columns
    df = df[['context', 'question', 'answers']]

    # Process the answers column
    df['answer_text'] = df['answers'].apply(lambda x: x['text'][0] if x['text'] else '')

    # Create a new DataFrame with the clause text and label
    clauses_df = pd.DataFrame({
        'clause_text': df['answer_text'],
        'label': df['question'].apply(lambda x: x.split('Highlight the parts (if any) of this contract related to "')[1].split('" that should be reviewed by a lawyer.')[0])
    })

    # Remove rows with empty clause text
    clauses_df = clauses_df[clauses_df['clause_text'] != '']

    # Save the preprocessed dataset to a CSV file
    output_path = os.path.join(data_dir, 'cuad_clauses.csv')
    clauses_df.to_csv(output_path, index=False)

    print(f"CUAD dataset downloaded and preprocessed. Saved to {output_path}")

if __name__ == '__main__':
    download_and_preprocess_cuad()