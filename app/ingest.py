
import os

from dotenv import load_dotenv

# Chargement des variables d'environnement
load_dotenv()

# Chargement des PDF
from langchain_community.document_loaders import (
    PyPDFDirectoryLoader
)

# Découpage des documents
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

# Modèle d'embeddings OpenAI
from langchain_openai import OpenAIEmbeddings

# Base vectorielle FAISS
from langchain_community.vectorstores import FAISS


# Dossiers du projet
DOCUMENTS_DIR = "documents"
VECTORSTORE_DIR = "vectorstore"


def ingest_documents():

    # 1. Charger tous les PDF du dossier documents/
    loader = PyPDFDirectoryLoader(DOCUMENTS_DIR)

    documents = loader.load()

    if not documents:
        raise ValueError("Aucun PDF trouvé dans documents/")

    print(f"{len(documents)} pages chargées.")

    # 2. Découper les documents en petits morceaux
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    print(f"{len(chunks)} chunks créés.")

    # 3. Transformer les chunks en embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # 4. Créer l'index vectoriel FAISS
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # 5. Sauvegarder l'index sur le disque
    vectorstore.save_local(VECTORSTORE_DIR)

    print("Index FAISS créé et sauvegardé !")


if __name__ == "__main__":
    ingest_documents()
