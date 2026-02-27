import re

def extract_numeric_claims(text: str):
    pattern = r"\b\d+\.?\d*\b"
    return re.findall(pattern, text)