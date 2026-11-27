
from dotenv import load_dotenv

load_dotenv()

from langchain_community.vectorstores import FAISS

from langchain_openai import (
    OpenAIEmbeddings,
    ChatOpenAI
)

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser


VECTORSTORE_DIR = "vectorstore"


# 1. Charger le modèle d'embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# 2. Charger l'index FAISS existant
# Important : utiliser uniquement un index créé
# et sauvegardé par notre propre application.
vectorstore = FAISS.load_local(
    VECTORSTORE_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)


# 3. Initialiser le modèle GPT
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 4. Créer le prompt
prompt = ChatPromptTemplate.from_template("""
Tu es un assistant spécialisé dans les documents
de l'entreprise.

Réponds à la question en utilisant uniquement
les informations présentes dans le contexte.

Si la réponse ne se trouve pas dans le contexte,
dis clairement que tu ne connais pas la réponse.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
""")


# 5. Créer une chaîne LangChain
rag_chain = prompt | llm | StrOutputParser()


# 6. Fonction principale du chatbot
def ask_question(question: str):

    # Rechercher les 3 chunks les plus pertinents
    documents = vectorstore.similarity_search(
        question,
        k=3
    )

    # Construire le contexte à partir des documents
    context = "\n\n".join(
        doc.page_content
        for doc in documents
    )

    # Envoyer le contexte et la question à GPT
    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    # Retourner la réponse et les sources
    sources = [
        {
            "source": doc.metadata.get("source", "Inconnue"),
            "page": doc.metadata.get("page", None)
        }
        for doc in documents
    ]

    return {
        "answer": answer,
        "sources": sources
    }
