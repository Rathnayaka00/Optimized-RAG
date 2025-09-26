# routes.py
from fastapi import APIRouter, UploadFile, File, Query
from pydantic import BaseModel
from services import process_pdf, query_rag
import shutil
import os

router = APIRouter()

class QueryRequest(BaseModel):
    question: str

@router.post("/upload_pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    include_sentences: bool = Query(False, description="Return generated table sentences with page/index metadata"),
):
    try:
        # Save uploaded file temporarily
        temp_file_path = f"./temp_{file.filename}"
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the PDF
        sentences_log = process_pdf(temp_file_path, return_sentences=include_sentences)
        
        # Clean up
        os.remove(temp_file_path)
        
        resp = {"message": "PDF processed and added to RAG pipeline successfully"}
        if include_sentences:
            resp["table_sentences"] = sentences_log or []
        return resp
    except Exception as e:
        return {"error": str(e)}

@router.post("/query")
async def query(request: QueryRequest):
    try:
        answer = query_rag(request.question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}