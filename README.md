# AmbedkarGPT-Intern-Task  
AI Intern Assignment – Kalpit Pvt Ltd, UK

This project implements a simple command-line RAG (Retrieval-Augmented Generation) system that answers questions based only on a speech excerpt by Dr. B. R. Ambedkar.

It uses:
- LangChain  
- ChromaDB (vector store)  
- HuggingFace MiniLM embeddings  
- Ollama (local LLM runtime)  
- Mistral / Llama models  
- Python 3.8+  

Everything runs locally without API keys or internet.

---

## Features

- Loads text from `speech.txt`
- Splits text into chunks
- Creates embeddings using `all-MiniLM-L6-v2`
- Stores embeddings in ChromaDB
- Retrieves relevant chunks
- Answers using a local LLM through Ollama
- CLI interface to ask questions
- Strict prompt to prevent hallucination
- Responds: “I don't know based on the speech.” for unrelated questions

---

## Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py
├── speech.txt
├── requirements.txt
└── README.md
```

---

# Installation & Setup

Follow the steps below to run the project.

---

## 1. Create & activate a virtual environment

```
python -m venv env
env\Scripts\activate     # Windows
source env/bin/activate  # Linux/Mac
```

---

## 2. Install dependencies

```
pip install -r requirements.txt
```

---

## 3. Install Ollama

Download Ollama from:  
https://ollama.com/download

### Pull required model:

For the original assignment (needs ≥6GB RAM):

```
ollama pull mistral
```

For low-RAM systems (recommended):

```
ollama pull llama3.2:1b
```

Check installed models:

```
ollama list
```

---

## 4. Run the program

```
python main.py
```

# Author

Name: **Bhushan Sutar**  
Assignment: **AI Intern – Kalpit Pvt Ltd, UK**

