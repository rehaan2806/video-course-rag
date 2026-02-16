import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib



BATCH_SIZE = 5        # Number of chunks per Ollama request
MAX_TEXT_LEN = 4000   # Truncate individual chunks beyond this character length
MAX_WORDS = 100       # bge-m3 is known to produce NaN for inputs > ~100-120 words

def _truncate_to_words(text, max_words):
    """Truncate text to at most max_words words."""
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words])
    return text

def _embed_batch(batch):
    """Send a single batch to Ollama and return the list of embeddings, or None on failure."""
    try:
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": "nomic-embed-text",
            "input": batch
        }, timeout=120)

        if r.status_code != 200:
            print(f"  Batch error from Ollama: {r.status_code} - {r.text}")
            return None

        return r.json().get("embeddings", None)
    except Exception as e:
        print(f"  Batch request failed: {e}")
        return None


def create_embedding(text_list):
    # --- Sanitize inputs ------------------------------------------------
    cleaned_list = []
    for text in text_list:
        t = str(text).strip() if text else ""
        if not t:
            t = " "                       # placeholder to keep alignment
        if len(t) > MAX_TEXT_LEN:
            t = t[:MAX_TEXT_LEN]          # truncate overly long chunks
        t = _truncate_to_words(t, MAX_WORDS)  # enforce word limit for bge-m3
        cleaned_list.append(t)

    if not cleaned_list:
        return []

    # --- Process in batches ---------------------------------------------
    all_embeddings = []
    for start in range(0, len(cleaned_list), BATCH_SIZE):
        batch = cleaned_list[start : start + BATCH_SIZE]
        result = _embed_batch(batch)

        if result is not None and len(result) == len(batch):
            all_embeddings.extend(result)
        else:
            # Fallback: try each item in the failed batch individually
            print(f"  Batch {start//BATCH_SIZE + 1} failed — retrying items individually...")
            for j, item in enumerate(batch):
                single = _embed_batch([item])
                if single is not None and len(single) == 1:
                    all_embeddings.append(single[0])
                else:
                    print(f"    Chunk {start + j} still failed, inserting zero vector.")
                    all_embeddings.append(None)  # placeholder; handled below

    # Replace any None placeholders with a zero-vector of the correct dimension
    dim = next((len(e) for e in all_embeddings if e is not None), 1024)
    all_embeddings = [e if e is not None else [0.0] * dim for e in all_embeddings]

    return all_embeddings

jsons = os.listdir("newjsons")  # List all the jsons 
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"newjsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    # embeddings = create_embedding([c['text'] for c in content['chunks']])
       
    # for i, chunk in enumerate(content['chunks']):
    #     chunk['chunk_id'] = chunk_id
    #     chunk['embedding'] = embeddings[i]
    #     chunk_id += 1
    #     my_dicts.append(chunk)
    embeddings = create_embedding([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk) 

df = pd.DataFrame.from_records(my_dicts)
# Save this dataframe
joblib.dump(df, 'embeddings.joblib')

