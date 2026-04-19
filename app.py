import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

st.set_page_config(page_title="Local RAG AI",layout="wide")

st.title(" Local AI Assistant (RAG)")

@st.cache_resource
def load_components():
    embeddings = HuggingFaceEmbeddings(
       model_name = "all-MiniLM-L6-v2"
)

    vector_db = FAISS.load_local(
        "Vector_store",
         embeddings,
        allow_dangerous_deserialization=True
)
    llm = Ollama(model="phi")
    return vector_db,llm

vector_db,llm = load_components()

query = st.text_input("Ask a question from your documents")

if st.button("Ask"):
   if query.strip() == "":
      st.warning("Please enter a question")
   else:
       with st.spinner("Thinking..."):
           docs = vector_db.similarity_search(query,k=3)
           context = "\n\n".join(doc.page_content for doc in docs)

           prompt = f"""
           Answer using only the context below.

           context:
           {context}

           Question:
           {query}
           """
           answer = llm.invoke(prompt)

       st.subheader("Answer")
       st.write(answer)
      
       st.subheader("Source Chunks")
       for i,doc in enumerate(docs,1):
           st.markdown(f"**Chunk {i}:**")
           st.write(doc.page_content)
            