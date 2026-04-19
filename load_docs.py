from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/Mysore Palace.pdf")
documents = loader.load()
print("Pages loaded:", len(documents))
print(documents[0].page_content)
