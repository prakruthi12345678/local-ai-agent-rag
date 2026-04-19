from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("data/Mysore Palace.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)

print("Total chunks created:",len(chunks))
print("\nFirst chunk content:\n")
print(chunks[0].page_content)

