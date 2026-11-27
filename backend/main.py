import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent)) 

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import de notre moteur RAG
from app.rag import ask_question
#######################################
# main.py
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()

# 🔑 Configuration CORS
origins = [
    "http://localhost:8501",          # Streamlit en local
    "http://127.0.0.1:8501",
   # "https://mon-app.streamlit.app",  # Streamlit Cloud
   # "https://mon-domaine.com",        # votre domaine en prod
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,          # ou ["*"] pour tout autoriser (⚠️ déconseillé en prod)
    allow_credentials=True,         # cookies / auth
    allow_methods=["*"],            # GET, POST, PUT, DELETE...
    allow_headers=["*"],            # Authorization, Content-Type...
)

class ChatRequest(BaseModel):
    message: str

@app.post("/api/chat")
async def chat(req: ChatRequest):
    return {"reply": f"Tu as dit : {req.message}"}

##########################################

# Initialisation de l'application
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Chatbot RAG démarré !")
    yield
    print("Chatbot RAG arrêté.")


app = FastAPI(
    title="Mon Chatbot RAG",
    description="Chatbot utilisant FastAPI, FAISS et LangChain",
    version="1.0.0",
    lifespan=lifespan
)


# Structure de la requête utilisateur
class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=2,
        max_length=2000,
        description="Question posée au chatbot"
    )


# Endpoint de vérification
@app.get("/")
def home():

    return {
        "message": "Bienvenue dans mon chatbot RAG !"
    }


# Endpoint pour poser une question
@app.post("/ask")
def chat(request: QuestionRequest):

    try:

        # Appeler notre moteur RAG
        result = ask_question(request.question)

        # Retourner le résultat
        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as e:

        # Gestion des erreurs
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la recherche : {str(e)}"
        )
