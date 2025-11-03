import pdfminer.high_level

def extract_text_from_pdf(pdf_path):
    """
    Extracts raw text from a PDF file using pdfminer.six.

    Args:
        pdf_path (str): Path to the PDF file.

    Returns:
        str: Extracted text from the PDF.
    """
    try:
        text = pdfminer.high_level.extract_text(pdf_path)
        return text
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF: {str(e)}")