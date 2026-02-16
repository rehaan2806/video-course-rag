# 🎓 Video Course RAG System

> **AI-Powered Course Navigator** — Ask natural language questions about any video course and get precise answers with video references and timestamps.

Built a complete **Retrieval-Augmented Generation (RAG)** pipeline that processes video course content and enables intelligent Q&A over it using locally-hosted LLMs via [Ollama](https://ollama.com).

---

## 🚀 How It Works

```
📹 Videos  →  🎵 Audio (FFmpeg)  →  📝 Transcripts (Whisper)  →  🧩 Chunks  →  🧠 Embeddings  →  💬 Q&A
```

| Step | Script | Description |
|------|--------|-------------|
| 1️⃣ | `process_video.py` | Extracts audio from video files using **FFmpeg** |
| 2️⃣ | `mp3_to_json.py` | Transcribes audio to text using **OpenAI Whisper** (large-v2) with Hindi → English translation |
| 3️⃣ | `merge_chunks.py` | Groups small subtitle chunks into larger, meaningful segments |
| 4️⃣ | `preprocess_json.py` | Generates vector embeddings for each chunk using **Nomic Embed Text** via Ollama |
| 5️⃣ | `process_incoming.py` | Handles user queries — finds relevant chunks via **cosine similarity** and generates answers using **DeepSeek-R1** |

---

## 🛠️ Tech Stack

- **Python** — Core language
- **OpenAI Whisper** (large-v2) — Speech-to-text / translation
- **FFmpeg** — Video → Audio extraction
- **Ollama** — Local LLM inference (no API keys needed!)
  - `nomic-embed-text` — Embedding model
  - `deepseek-r1` — Answer generation (Chain-of-Thought reasoning)
- **scikit-learn** — Cosine similarity for semantic search
- **pandas + joblib** — Data processing and persistence
- **NumPy** — Vector operations

---

## 📦 Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- [FFmpeg](https://ffmpeg.org) installed and in PATH

### Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/video-course-rag.git
cd video-course-rag

# Install Python dependencies
pip install pandas scikit-learn numpy joblib requests openai-whisper

# Pull required Ollama models
ollama pull nomic-embed-text
ollama pull deepseek-r1
```

---

## ▶️ Usage

### Step 1: Prepare Your Videos
Place your course videos in the `Videos/` folder with the naming format:
```
Video Title #<number> ｜ ... [id].mp4
```

### Step 2: Run the Pipeline
```bash
# Extract audio from videos
python process_video.py

# Transcribe audio to JSON
python mp3_to_json.py

# Merge small chunks into groups
python merge_chunks.py

# Generate embeddings
python preprocess_json.py
```

### Step 3: Ask Questions!
```bash
python process_incoming.py
```
```
Ask a Question: Where were forms taught?

Answer: Forms were covered in Video 8 (HTML Forms) starting at timestamp 2:15...
```

---

## 📁 Project Structure

```
📂 video-course-rag/
├── process_video.py       # Video → Audio extraction
├── mp3_to_json.py         # Audio → Transcripts (Whisper)
├── merge_chunks.py        # Chunk grouping/merging
├── preprocess_json.py     # Embedding generation
├── process_incoming.py    # Query processing & answer generation
├── read_chunks_gpt.py     # Alternative embedding script (BGE-M3)
├── stt.py                 # Speech-to-text utility
├── Videos/                # Source video files
├── audios/                # Extracted audio files
├── jsons/                 # Raw transcription JSONs
├── newjsons/              # Merged/grouped chunk JSONs
└── embeddings.joblib      # Pre-computed embedding vectors
```

---

## 🔑 Key Features

- 🏠 **Fully Local** — No API keys, no cloud costs. Everything runs on your machine.
- 🌐 **Multilingual** — Whisper translates Hindi (or any language) to English transcripts.
- 🎯 **Precise Answers** — Returns specific video numbers and timestamps.
- 🧠 **Smart Reasoning** — DeepSeek-R1 uses Chain-of-Thought for accurate, grounded answers.
- ⚡ **Fast Search** — Cosine similarity over pre-computed embeddings for instant retrieval.

---

## 🤝 Contributing

Feel free to fork this project, open issues, or submit pull requests!

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ using Ollama, Whisper & Python
</p>
