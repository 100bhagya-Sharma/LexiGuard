import spacy
from transformers import pipeline, BertTokenizer, BertForSequenceClassification
from gensim import corpora
from gensim.models import LdaModel
from sklearn.preprocessing import LabelEncoder
import joblib
import torch
import re
from .text_extraction import extract_text_from_pdf
import os

# Load spaCy model for NER
nlp = spacy.load("en_core_web_sm")

# Load summarization pipeline
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Load clause classifier (using the new CUAD model with 40 clause types)
model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'cuad_clause_classifier_bert'))
tokenizer = BertTokenizer.from_pretrained(model_dir)
model = BertForSequenceClassification.from_pretrained(model_dir)
label_encoder = joblib.load(os.path.abspath(os.path.join(model_dir, 'label_encoder.pkl')))

def extract_entities(text):
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

def perform_topic_modeling(texts, num_topics=5):
    if not texts:
        return [("No topics could be generated due to insufficient text.",)]
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(text) for text in texts]
    if not corpus:
        return [("No topics: empty corpus after processing.",)]
    lda = LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=15)
    topics = lda.print_topics(num_words=4)
    return topics

def summarize_text(text, max_length=130, min_length=30):
    if not text or len(text) < min_length:
        return "Text is too short for summarization."
    try:
        summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        if not summary:
            return "No summary generated."
        return summary[0]['summary_text']
    except IndexError:
        return "Could not generate a summary for this document. The content may be empty or un-readable."

def classify_clause(clause):
    inputs = tokenizer(clause, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()
    return label_encoder.inverse_transform([predicted_class])[0]

def split_into_clauses(text):
    if not text.strip():
        return []
    # Simple clause splitting using regex (can be improved)
    clauses = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
    return [clause.strip() for clause in clauses if clause.strip()]

def process_contract(pdf_path):
    text = extract_text_from_pdf(pdf_path).strip()
    
    # Entity Extraction
    entities = extract_entities(text)
    
    # Topic Modeling (split text into sentences for topics)
    sentences = [sent.text.split() for sent in nlp(text).sents if sent.text.strip()]
    topics = perform_topic_modeling(sentences)
    
    # Summarization
    summary = summarize_text(text)
    
    # Clause Classification
    clauses = split_into_clauses(text)
    classified_clauses = {}
    for clause in clauses:
        if clause:
            try:
                classified_clauses[clause] = classify_clause(clause)
            except Exception as e:
                classified_clauses[clause] = f"Error classifying: {str(e)}"
    
    return {
        'entities': entities,
        'topics': topics,
        'summary': summary,
        'classified_clauses': classified_clauses
    }

if __name__ == "__main__":
    # Test the NLP engine
    result = process_contract('path/to/sample.pdf')  # Replace with actual path
    print(result)