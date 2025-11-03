# LexiGuard: Contract Analysis Tool

LexiGuard is a Streamlit-based app for rapid contract review. Upload a PDF and get:

- Named entities (organizations, people, dates, money) in a clean table
- Topics (top terms per topic) extracted via unsupervised modeling
- Full document summary plus a brief highlights section
- Clause classification powered by a CUAD-based BERT model (40 categories)
- Web-friendly report with JSON/CSV exports

## Quick Start

### Prerequisites
- Python 3.10+ (tested on 3.12)
- Pip

### Setup (Windows)
```powershell
# Clone and enter the project
git clone https://github.com/<your-username>/LexiGuard.git
cd LexiGuard

# Create and activate a virtual environment
python -m venv venv
./venv/Scripts/Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm

# Run the app
python -m streamlit run app.py
```
The app will be available at `http://localhost:8501`.

## Usage
- Upload a contract PDF from the sidebar/upload widget
- Review:
  - Brief Summary & Key Highlights
  - Extracted Entities (with expanders for long lists)
  - Topics (top terms per topic)
  - Full Summary
  - Classified Clauses (label + clause text)
- Export under "Download Report":
  - JSON report for all sections
  - CSV for classified clauses

## Project Structure
- `app.py` — Streamlit UI
- `src/nlp_engine.py` — NER, topics, summary, clause classification
- `src/text_extraction.py` — PDF text extraction
- `models/cuad_clause_classifier_bert/` — CUAD BERT model + label encoder
- `requirements.txt` — pinned dependencies for deployment stability

## Model Notes
- CUAD clause classifier (40 categories) is loaded from `models/cuad_clause_classifier_bert/`.
- Ensure the directory contains `model.safetensors`, tokenizer files, and `label_encoder.pkl`.

## Deployment
- Streamlit Cloud: push this repo and set the app file to `app.py`
- Hugging Face Spaces: use the Streamlit template and upload the repo
- Any platform: make sure the model files are present and `requirements.txt` is used

## Troubleshooting
- Streamlit not found: run `python -m streamlit run app.py` or reinstall `streamlit`
- spaCy model error: run `python -m spacy download en_core_web_sm`
- Empty summary or entities: verify your PDF has selectable text (not scanned images)

## Acknowledgments
- CUAD dataset (Contract Understanding Atticus Dataset)
- spaCy, Transformers, PyTorch, pdfminer.six, Gensim, pandas, Streamlit