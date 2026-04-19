from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(
     model_name = "all-MiniLM-L6-v2"
)

vector_db = FAISS.load_local(
        "vector_store",
         embeddings,
             allow_dangerous_deserialization=True
)

query = "Summarize key points"

docs = vector_db.similarity_search(query,k=3)

print(" Question:",query)
print("/n Top Relevant Chunks:\n")

for i ,doc in enumerate(docs,1):
     print(f"---chunk {i} ----")
print(doc.page_content)
print()
