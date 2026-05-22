from langchain_text_splitters import CharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import (
    HuggingFaceEmbeddings
)


def crear_vectorstore():

    with open(
        "ai_engine/knowledge/churn_knowledge.txt",
        "r",
        encoding="utf-8"
    ) as f:

        texto = f.read()

    splitter = CharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
    )

    docs = splitter.create_documents([texto])

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        docs,
        embeddings
    )

    vectorstore.save_local(
        "vectorstore/faiss_index"
    )


if __name__ == "__main__":

    crear_vectorstore()