import pandas as pd
import numpy as np
import re

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)

    return text

def combine_title_description():
    pass