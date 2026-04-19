import whisper

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama 

whisper_model = whisper.load_model("base")

print("Transcribing audio..")
result = whisper_model.transcribe("question.wav")
query = result["text"]
print("You said:",query)

embeddings = HuggingFaceEmbeddings(
     model_name = " all-MiniLM-L6-v2"
)

vector_db = FAISS.load_local(
     "Vector_store",
      embeddings,
      allow_dangerous_deserialization=True
)

llm=Ollama(model="phi")

docs=vector_db.similarity_search(query,k=3)

context = "\n\n".join(doc.page_content for doc in docs)

prompt = f"""
Answer usimg only the context below.

context:
{context}

Question:
{query}
"""

answer = llm.invoke(prompt)

print("Answer:",answer)
