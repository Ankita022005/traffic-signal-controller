import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def build_vector_store():
    print("--- Starting Vector Ingestion ---")
    try:
        if not os.path.exists("medical_kb.txt"):
            print("❌ Error: medical_kb.txt missing!")
            return

        with open("medical_kb.txt", "r", encoding="utf-8") as f:
            text = f.read()

        if not text.strip():
            print("❌ Error: medical_kb.txt is empty!")
            return

        print("Medical KB loaded successfully.")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
        docs = text_splitter.create_documents([text])

        print(f"Created {len(docs)} text chunk(s). Generating local embeddings...")

        # Free local embedding model
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        print("✅ Vector database successfully generated in ./chroma_db")

    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    build_vector_store()