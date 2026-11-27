
import streamlit as st
import requests

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Mon Chatbot RAG",
    page_icon="🤖",
    layout="wide"
)

# URL de notre backend FastAPI
API_URL = "http://localhost:8000/ask"


# ==========================================
# STYLE ET TITRE
# ==========================================

st.title("🤖 Mon Chatbot RAG")

st.caption(
    "Pose des questions sur tes documents "
    "et obtiens des réponses grâce à l'IA."
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙️ Configuration")

    st.write("Architecture utilisée :")

    st.markdown("""
    - **Frontend :** Streamlit
    - **Backend :** FastAPI
    - **Orchestration :** LangChain
    - **Vector Store :** FAISS
    - **LLM :** GPT
    """)

    st.divider()

    # Vérification de la disponibilité de l'API
    if st.button("Vérifier le serveur"):

        try:
            response = requests.get(
                "http://localhost:8000/",
                timeout=5
            )

            if response.status_code == 200:
                st.success("Backend connecté !")
            else:
                st.error("Le backend ne répond pas correctement.")

        except requests.exceptions.RequestException:
            st.error("Impossible de contacter FastAPI.")

    # Bouton pour effacer la conversation
    if st.button("🗑️ Effacer la conversation"):

        st.session_state.messages = []
        st.rerun()


# ==========================================
# HISTORIQUE DES CONVERSATIONS
# ==========================================

# Initialiser l'historique lors du premier lancement
if "messages" not in st.session_state:
    st.session_state.messages = []


# Afficher les anciens messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Afficher les sources si disponibles
        if message.get("sources"):

            with st.expander("📚 Sources utilisées"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['source']} "
                        f"- Page {source.get('page', 'N/A')}"
                    )


# ==========================================
# ZONE DE SAISIE UTILISATEUR
# ==========================================

question = st.chat_input(
    "Pose ta question sur tes documents..."
)


# ==========================================
# TRAITEMENT DE LA QUESTION
# ==========================================

if question:

    # 1. Afficher la question utilisateur
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # 2. Appeler le backend FastAPI
    with st.chat_message("assistant"):

        with st.spinner("Recherche dans les documents..."):

            try:

                response = requests.post(
                    API_URL,
                    json={
                        "question": question
                    },
                    timeout=120
                )

                # Vérifier les erreurs HTTP
                response.raise_for_status()

                # Récupérer la réponse JSON
                result = response.json()

                answer = result.get(
                    "answer",
                    "Aucune réponse disponible."
                )

                sources = result.get(
                    "sources",
                    []
                )

                # 3. Afficher la réponse
                st.markdown(answer)

                # 4. Afficher les sources
                if sources:

                    with st.expander("📚 Sources utilisées"):

                        for source in sources:

                            st.write(
                                f"📄 {source['source']} "
                                f"- Page {source.get('page', 'N/A')}"
                            )

                # 5. Enregistrer la réponse
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.Timeout:

                st.error(
                    "Le serveur met trop de temps à répondre."
                )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Impossible de contacter FastAPI. "
                    "Vérifie que le backend est démarré."
                )

            except requests.exceptions.HTTPError as e:

                st.error(
                    f"Erreur HTTP : {e}"
                )

            except requests.exceptions.RequestException as e:

                st.error(
                    f"Erreur de communication : {e}"
                )

            except ValueError:

                st.error(
                    "La réponse du serveur n'est pas un JSON valide."
                )

            except Exception as e:

                st.error(
                    f"Une erreur est survenue : {e}"
                )
