from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

embeddings = HuggingFaceEmbeddings(
     model_name = "all-MiniLM-L6-v2"
)

vector_db = FAISS.load_local(
      "vector_store",
       embeddings,
       allow_dangerous_deserialization=True
)

question = "Explain the main topic of the document"

docs = vector_db.similarity_search(question,k=3)

context = "\n\n".join(doc.page_content for doc in docs)

prompt = f"""
You are an AI assistant.
Answer the question using ONLY the context below.
If the answer is not in the context,say "I don't know".

context:
{context}

Question:
{question}
"""
llm = Ollama(model="phi")
answer = llm.invoke(prompt)

print("\n Final Answer: \n")
print(answer)