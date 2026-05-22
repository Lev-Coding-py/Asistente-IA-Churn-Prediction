from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import (
    HuggingFaceEmbeddings
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(

    "vectorstore/faiss_index",

    embeddings,

    allow_dangerous_deserialization=True
)


def buscar_contexto(query):

    docs = db.similarity_search(
        query,
        k=3
    )

    contexto = "\n".join(
        [doc.page_content for doc in docs]
    )

    return contexto