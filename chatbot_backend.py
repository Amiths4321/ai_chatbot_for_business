import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 1. Initialize FastAPI Interface
app = FastAPI(title="Sellable Core AI Chatbot Engine")

# Enable CORS so external website frontends can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Configure Remote GPU Infrastructure via ZeroTier
REMOTE_OLLAMA_HOST = "http://10.22.39.192:11434/v1"
MODEL_NAME = "qwen2.5vl:latest"  # Your reliable, high-performance local model tag

# Initialize the model instance using OpenAI compatibility layer
llm = ChatOpenAI(
    base_url=REMOTE_OLLAMA_HOST,
    api_key="ollama",
    model=MODEL_NAME,
    temperature=0.2  # Low temperature keeps the support bot factual and precise
)

# Use a cost-free, lightweight local embedding system or point to remote embeddings
# For simplicity, we parse direct keyword context matches, or you can use local Ollama embeddings:
embeddings = OpenAIEmbeddings(base_url=REMOTE_OLLAMA_HOST, api_key="ollama", model="nomic-embed-text")

# 3. Setup Memory Storage for Sessions
session_memory_store = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

def get_session_history(session_id: str):
    if session_id not in session_memory_store:
        session_memory_store[session_id] = ChatMessageHistory()
    return session_memory_store[session_id]

# 4. Define Prompt System Guardrails
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an elite, friendly Customer Support AI Agent for our business.\n"
        "Answer the user's questions using ONLY the provided business contexts below. "
        "If you do not know the answer or if it's not in the context, politely say: "
        "'I am sorry, I don't have that specific information on hand. Let me collect your email to pass this to a human agent.'\n\n"
        "Business Rules Context:\n"
        "1. Our hours are 9 AM - 6 PM IST.\n"
        "2. Premium accounts are upgraded via the Billing Dashboard tab.\n"
        "3. Refund window is strictly 14 days via support@workspace.com.\n\n"
        "Do not hallucinate or make up features."
    )),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Create conversational processing chain
conversational_chain = qa_prompt | llm
bot_with_history = RunnableWithMessageHistory(
    conversational_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest):
    try:
        # Stream the prompt generation execution through our remote Qwen engine
        response = bot_with_history.invoke(
            {"input": payload.message},
            config={"configurable": {"session_id": payload.session_id}}
        )
        
        return {
            "session_id": payload.session_id,
            "response": response.content.strip()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Hosted on 8002 to avoid local network socket errors
    print("🚀 Booting Core AI Chatbot Gateway Service on Port 8002...")
    uvicorn.run(app, host="0.0.0.0", port=8002)