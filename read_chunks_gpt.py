import requests
import os
import json
import pandas as pd
import joblib


OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"


def create_embeddings_safe(text_list, source_name):
    embeddings = []

    for idx, text in enumerate(text_list):
        if not text or not text.strip():
            print(f"⚠️ Skipping empty chunk {idx} in {source_name}")
            continue

        r = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": text
            }
        )

        data = r.json()

        if "error" in data:
            print(
                f"❌ Ollama error in {source_name}, chunk {idx}: {data['error']}"
            )
            continue

        # ✅ YOUR OLLAMA RETURNS "embeddings"
        embeddings.append(data["embeddings"][0])

    return embeddings


def main():
    json_dir = "jsons"
    json_files = os.listdir(json_dir)

    all_chunks = []
    chunk_id = 0

    for json_file in json_files:
        file_path = os.path.join(json_dir, json_file)

        with open(file_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        print(f"\nCreating embeddings for {json_file}")

        chunks = content.get("chunks", [])
        texts = [c.get("text", "") for c in chunks]

        embeddings = create_embeddings_safe(texts, json_file)

        if not embeddings:
            print(f"❌ No embeddings created for {json_file}, skipping file")
            continue

        if len(embeddings) != len([t for t in texts if t.strip()]):
            print(
                f"⚠️ Warning: embedding count mismatch in {json_file} "
                f"(chunks={len(texts)}, embeddings={len(embeddings)})"
            )

        emb_idx = 0
        for chunk in chunks:
            text = chunk.get("text", "")

            if not text or not text.strip():
                continue

            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = embeddings[emb_idx]

            all_chunks.append(chunk)

            chunk_id += 1
            emb_idx += 1

    if not all_chunks:
        raise RuntimeError("❌ No embeddings were generated for any file")

    df = pd.DataFrame.from_records(all_chunks)

    joblib.dump(df, "embeddings.joblib")
    print("\n✅ Embeddings saved to embeddings.joblib")


if __name__ == "__main__":
    main()
