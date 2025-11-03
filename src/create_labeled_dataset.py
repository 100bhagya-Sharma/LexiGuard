import pandas as pd
from datasets import load_dataset
import traceback
import os

print("Starting script...")

# Categories to include
categories = [
    'termination_for_convenience',
    'governing_law',
    'non_compete',
    'confidentiality',
    'liability'
]

data = []
for cat in categories:
    task_name = f'cuad_{cat}'
    try:
        print(f"Loading dataset for {task_name}")
        ds = load_dataset('nguha/legalbench', task_name, split='test', trust_remote_code=True)
        print(f"Loaded {len(ds)} items for {task_name}")
        for item in ds:
            if item['answer'] == 'Yes':  # Positive example for this category
                data.append({'clause_text': item['text'], 'label': cat})
    except Exception as e:
        print(f"Error loading {task_name}: {e}")
        print(traceback.format_exc())

# Create DataFrame and save to CSV
print("Creating DataFrame...")
df = pd.DataFrame(data)
output_path = os.path.join('data', 'contracts', 'labeled_clauses.csv')
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df.to_csv(output_path, index=False)

print(f"Saved {len(df)} labeled clauses to {output_path}")