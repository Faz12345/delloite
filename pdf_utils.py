import fitz  # PyMuPDF
import os

def extract_text_from_pdf(pdf_path, output_txt_path):
    text = ""
    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            text += page.get_text("text")
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
