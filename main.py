from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf.errors import PdfReadError

from rag import ask, index_pdf

app = FastAPI(title="Чат по PDF")


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_pdf(request: AskRequest):
    return ask(request.question)


@app.post("/pdf-file")
def upload_pdf(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Загрузите файл PDF")
    try:
        index_pdf(file.file)
    except (ValueError, PdfReadError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"message": "PDF загружен"}