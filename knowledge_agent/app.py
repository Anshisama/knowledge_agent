from fastapi import FastAPI
from pydantic import BaseModel
from rag_engine import retrieve, generate_answer
app = FastAPI(title="Simple Knowledge Agent")
class QueryRequest(BaseModel):
    question: str
@app.get("/")
def root():
    return {"message": "Knowledge Agent is running."}
@app.post("/ask")
def ask(req: QueryRequest):
    docs = retrieve(req.question)
    result = generate_answer(req.question, docs)
    return result
