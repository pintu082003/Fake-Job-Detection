import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text_simple(s):
    """
    Basic cleaning:
    - lowercase
    - remove html tags, urls, numbers, special chars
    - remove stopwords
    """
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)             
    s = re.sub(r"http\S+|www\.\S+", " ", s)    
    s = re.sub(r"[^a-z\s]", " ", s)            
    toks = s.split()
    toks = [w for w in toks if w not in ENGLISH_STOP_WORDS and len(w) > 2]
    return " ".join(toks)
