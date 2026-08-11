import re

def tokenize(text):
    # Strip leading/trailing quote characters often typed in terminals
    text = text.strip().strip('"').strip("'")
    # Lowercase and split text into words and punctuation
    tokens = re.findall(r"\w+(?:'\w+)?|[^\w\s]", text.lower())
    return [t for t in tokens if t.strip()]
