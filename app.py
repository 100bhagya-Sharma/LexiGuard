import streamlit as st
from src.nlp_engine import process_contract
from collections import Counter
import json
from io import StringIO
import csv
import pandas as pd
import re

st.title("LexiGuard: Contract Analysis Tool")

uploaded_file = st.file_uploader("Upload a contract PDF", type="pdf")

if uploaded_file is not None:
    # Save the uploaded file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())

    # Process the contract
    try:
        with st.spinner("Analyzing contract..."):
            results = process_contract("temp.pdf")
        st.success("Analysis complete")
    except Exception as e:
        st.error(f"Error analyzing the contract: {e}")
        # Clean up temp file
        import os
        os.remove("temp.pdf")
        raise

    # Create a brief summary section with key highlights
    st.header("Brief Summary & Key Highlights")

    # Display the summary
    if results['summary'] and results['summary'] != "Could not generate a summary for this document. The content may be empty or un-readable.":
        st.subheader("Document Summary")
        st.write(results['summary'])

    # Extract and display key highlights
    st.subheader("Key Highlights")

    # Count clause types to identify most common clauses
    clause_types = Counter([label for label in results['classified_clauses'].values()])
    most_common_clauses = clause_types.most_common(3)

    # Display most common clause types
    st.write("**Most Common Clause Types:**")
    for clause_type, count in most_common_clauses:
        st.write(f"- {clause_type} ({count} instances)")

    # Extract important entities (organizations, people, dates, money)
    important_entities = []
    for entity, entity_type in results['entities']:
        if entity_type in ['ORG', 'PERSON', 'DATE', 'MONEY']:
            important_entities.append((entity, entity_type))

    if important_entities:
        st.write("**Key Entities:**")
        for entity, entity_type in important_entities[:5]:  # Show top 5 entities
            st.write(f"- {entity} ({entity_type})")

    # Original detailed sections
    st.header("Extracted Entities")
    entities = results['entities']
    if entities:
        entities_df = pd.DataFrame(entities, columns=['Entity', 'Type'])
        st.dataframe(entities_df.head(50), use_container_width=True)
        with st.expander("View all entities"):
            st.dataframe(entities_df, use_container_width=True)
    else:
        st.write("No entities extracted.")

    st.header("Topics")
    topics = results['topics']
    topic_rows = []
    for item in topics:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            topic_id, topic_str = item[0], item[1]
        else:
            topic_id, topic_str = None, str(item)
        words = [m.group(1) for m in re.finditer(r'"([^\"]+)"', topic_str)]
        topic_rows.append({'Topic': topic_id, 'Top Terms': ', '.join(words[:10])})
    topics_df = pd.DataFrame(topic_rows)
    if not topics_df.empty:
        st.table(topics_df)
    else:
        st.write("No topics available.")

    st.header("Full Summary")
    st.write(results['summary'])

    st.header("Classified Clauses")
    clauses_df = pd.DataFrame(
        [{'Label': label, 'Clause': clause} for clause, label in results['classified_clauses'].items()]
    )
    st.dataframe(clauses_df, use_container_width=True)

    # Web-friendly structured report and downloads
    st.header("Download Report")
    report = {
        "summary": results['summary'],
        "highlights": {
            "most_common_clause_types": [{"type": ct, "count": count} for ct, count in most_common_clauses],
            "key_entities": [{"text": e, "label": t} for e, t in important_entities]
        },
        "topics": results['topics'],
        "clause_classifications": [{"clause": clause, "label": label} for clause, label in results['classified_clauses'].items()]
    }

    report_json_str = json.dumps(report, ensure_ascii=False, indent=2)
    st.subheader("JSON Report Preview")
    st.code(report_json_str, language='json')
    st.download_button(
        label="Download JSON Report",
        data=report_json_str,
        file_name="lexiguard_report.json",
        mime="application/json"
    )

    # CSV download for classified clauses
    csv_buffer = StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["Label", "Clause"])
    for clause, label in results['classified_clauses'].items():
        writer.writerow([label, clause])

    st.download_button(
        label="Download Clauses CSV",
        data=csv_buffer.getvalue(),
        file_name="lexiguard_clauses.csv",
        mime="text/csv"
    )

    # Clean up temp file
    import os
    os.remove("temp.pdf")