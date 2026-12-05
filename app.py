
import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
import tempfile

st.set_page_config(page_title="PDF Q&A Bot", page_icon="📄")
st.title("📄 Ask Your PDF")
st.write("Upload a PDF and ask questions about its content.")

# قراءة المفتاح من متغيرات البيئة (وليس كتابته)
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
        with st.spinner("Processing..."):
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = text_splitter.split_documents(documents)
            
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_documents(chunks, embeddings)
            
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
            st.session_state.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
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
