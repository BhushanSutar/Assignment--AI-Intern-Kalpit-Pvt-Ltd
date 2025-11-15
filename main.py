import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# ----------------------------------------------------
# STEP 1: Load the speech text
# ----------------------------------------------------
def load_text():
    loader = TextLoader("speech.txt")
    documents = loader.load()
    return documents

# ----------------------------------------------------
# STEP 2: Split text into chunks
# ----------------------------------------------------
def split_docs(documents):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    return chunks

# ----------------------------------------------------
# STEP 3: Create embeddings + Chroma vector store
# ----------------------------------------------------
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory="db"
    )
    return vectordb

# ----------------------------------------------------
# STEP 4 & 5: Build RAG -> RetrievalQA + Ollama (Strict Mode)
# ----------------------------------------------------
def build_qa_pipeline(vectordb):

    # Use mistral if RAM allows, else user can switch to smaller model
    llm = Ollama(model="mistral")   # change to "llama3.2:1b" if RAM is low

    retriever = vectordb.as_retriever(
        search_kwargs={"k": 3}
    )

    # Strict prompt to avoid hallucination
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a Q&A assistant. Answer ONLY using the context below from Dr. B.R. Ambedkar's speech.

CONTEXT:
{context}

QUESTION:
{question}

If the answer is not in the context, reply exactly:
"I don't know based on the speech."

ANSWER:
""".strip()
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
    )
    return qa

# ----------------------------------------------------
# STEP 6: CLI Chat Interface
# ----------------------------------------------------
def start_cli(qa):
    print("\n--- AmbedkarGPT Q&A CLI ---")
    print("Ask questions about the speech.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        response = qa.invoke({"query": question})
        print("\nAnswer:", response["result"])
        print("\n-------------------------\n")

# ----------------------------------------------------
# MAIN EXECUTION
# ----------------------------------------------------
if __name__ == "__main__":

    print("Loading text...")
    docs = load_text()

    print("Splitting into chunks...")
    chunks = split_docs(docs)

    print("Creating vector store...")
    vectordb = create_vector_store(chunks)

    print("Building QA pipeline...")
    qa = build_qa_pipeline(vectordb)

    print("Starting CLI...")
    start_cli(qa)
