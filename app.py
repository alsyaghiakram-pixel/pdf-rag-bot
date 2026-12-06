
import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
import tempfile

st.set_page_config(page_title="Advanced PDF Q&A", page_icon="📄")
st.title("📄 Advanced PDF Q&A (Hybrid Search)")
st.write("Upload a PDF and ask questions. The system uses Hybrid Search (FAISS + BM25) for better accuracy.")

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("Please set GOOGLE_API_KEY environment variable.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    if st.button("Process PDF"):
        with st.spinner("Processing PDF and building indices..."):
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            
            # إضافة بيانات الصفحة لكل جزء (للاقتباس)
            for doc in documents:
                doc.metadata["source"] = uploaded_file.name
                
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = text_splitter.split_documents(documents)
            
            # 1. Dense Retriever (FAISS)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_documents(chunks, embeddings)
            dense_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            
            # 2. Sparse Retriever (BM25)
            sparse_retriever = BM25Retriever.from_documents(chunks)
            sparse_retriever.k = 3
            
            # 3. Ensemble Retriever (Hybrid Search)
            ensemble_retriever = EnsembleRetriever(
                retrievers=[dense_retriever, sparse_retriever],
                weights=[0.5, 0.5]
            )
            
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
            
            st.session_state.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=ensemble_retriever,
                return_source_documents=True
            )
            st.success("PDF processed! You can now ask questions.")

if "qa_chain" in st.session_state:
    question = st.text_input("Ask a question:")
    if question:
        with st.spinner("Thinking..."):
            result = st.session_state.qa_chain.invoke({"query": question})
            st.write("**Answer:**")
            st.write(result['result'])
            
            # عرض المصادر (Citations)
            st.write("---")
            st.write("**Sources:**")
            for i, doc in enumerate(result['source_documents']):
                page = doc.metadata.get('page', 'Unknown')
                source = doc.metadata.get('source', 'Unknown')
                st.write(f"- Document: {source}, Page: {page}")
                st.caption(doc.page_content[:200] + "...")
