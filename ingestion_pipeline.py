import os
#import json

#from langchain_community.document_loaders import PyPDFLoader
#from langchain_text_splitters import RecursiveCharacterTextSplitter

from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# loading the documents


def load_documents(pdf_path="Common_FAQ_Hotel_Industry.pdf"):
    print(f"Loading PDF: {pdf_path}")

    reader = PdfReader(pdf_path)

    documents = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path,
                    "page": page_num + 1
                }
            )
        )

    print(f"Loaded {len(documents)} pages")

    return documents
'''def load_documents(docs_path='Common_FAQ_Hotel_Industry.pdf'):
    print(f"Loading documents from {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"the directory{docs_path}doesnot exist,please create it and add title")

    loader = PyPDFLoader(docs_path)
    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f" no pdf files found in{docs_path}please add your documents")

    for i, doc in enumerate(documents[::2]):
        print(f"\n Document{i+1}")
        print(f"  Source:{doc.metadata['source']}")
        print(f"  Content_length:{len(doc.page_content)} characters")
        print(f"  Content preview:{doc.page_content[:100]}....")
        print(f"  Metadata:{doc.metadata}")'''

    #return documents

# QA-BASED CHUNKING (IMPORTANT FIX)
# -----------------------------
def create_qa_chunks(documents):
    print("Creating FAQ Documents...")

    chunks = []

    for doc in documents:
        text = doc.page_content

        # Normalize text
        lines = [line.strip() for line in text.split("\n")]

        i = 0
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue

            question = lines[i].strip()

            answer_lines = []
            i += 1

            while i < len(lines) and not lines[i].strip().endswith("?"):

                if lines[i].strip():
                    answer_lines.append(lines[i].strip())

                i += 1

            answer = " ".join(answer_lines)

            if question and answer:

                chunks.append(
                    Document(
                        page_content=f"Question: {question}\nAnswer: {answer}",
                        metadata={
                            "question": question,
                            "answer": answer
                        }
                    )
                )

    print(f"Total QA chunks created: {len(chunks)}")

    return chunks
 

# Chunking


"""def create_chunks(documents, chunk_size=500, chunk_overlap=100):
    print("Splitting documents into chunks")

    text_splitter = Recursive
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)

       if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n ---Chunk{i+1}---")
            print(f"  Source:{chunk.metadata['source']}")
            print(f"  length:{len(chunk.page_content)} characters")
            print(f"  Content:")
            print(f"{chunk.page_content}")
            print(f"-"*50)
        if len(chunks) > 5:
            print(f"\n --- add {len(chunks)-5} more chunks")"""

    #return chunks

# Embedding and storing in Vector


def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("creating Embeddings and storing in Vector Database")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("---creating a vector store---")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        # collection_metadata={"hnsw:Space": "cosine"}
    )

    print("finished creating vector store")
    print(f"vector store created and stored {persist_directory}")

    return vector_store

# Debug: Inspect stored vectors


"""def inspect_vectors(persist_directory="db/chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model
    )

    results = vectorstore.get(include=["documents", "metadatas", "embeddings"])

    for i in range(min(2, len(results["documents"]))):
        print(f"\n--- Vector {i+1} ---")
        print("Text:", results["documents"][i][:200], "...")
        print("Metadata:", results["metadatas"][i])
        print("Embedding (first 10 dims):", results["embeddings"][i][:10])

    # Convert embeddings to lists before dumping
    import numpy as np
    results["embeddings"] = [emb.tolist() if isinstance(emb, np.ndarray) else emb
                             for emb in results["embeddings"]]

    with open("vectors_debug.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nFull vectors dumped to vectors_debug.json")"""



def main():
    print("main method")
    documents = load_documents(pdf_path='Common_FAQ_Hotel_Industry.pdf')
    chunks = create_qa_chunks(documents)
    vector_store = create_vector_store(chunks)
    #inspect_vectors()


if __name__ == "__main__":
    main()
