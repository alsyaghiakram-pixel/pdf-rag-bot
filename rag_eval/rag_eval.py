
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

loader = PyPDFLoader("sample.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embeddings)

dense = vector_store.as_retriever(search_kwargs={"k": 1})
sparse = BM25Retriever.from_documents(chunks)
sparse.k = 1
hybrid = EnsembleRetriever(retrievers=[dense, sparse], weights=[0.5, 0.5])

questions = ["What is the salary?", "What is the notice period?", "Where is the location?"]

def hit_rate(retriever, questions):
    hits = 0
    for q in questions:
        results = retriever.invoke(q)
        if any("120,000" in doc.page_content or "30 days" in doc.page_content or "remote" in doc.page_content.lower() for doc in results):
            hits += 1
    return hits / len(questions)

print(f"FAISS Hit Rate: {hit_rate(dense, questions):.2f}")
print(f"BM25 Hit Rate: {hit_rate(sparse, questions):.2f}")
print(f"Hybrid Hit Rate: {hit_rate(hybrid, questions):.2f}")
