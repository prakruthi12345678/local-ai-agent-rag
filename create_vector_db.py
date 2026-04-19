from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("data/Mysore Palace.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
   chunk_size = 500,
   chunk_overlap= 100
)

chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
     model_name = "all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(chunks,embeddings)

vector_db.save_local("Vector_store")
print("Vector database created and saved successfully")
