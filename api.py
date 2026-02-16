import os
import re
import asyncio
import shutil
from pathlib import Path
from typing import Optional
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

import rag_agent


# Config

BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


# Helpers

def secure_filename(filename: str) -> str:
    """
    Very small sanitiser:
    - strips directory components
    - keeps only safe chars (alnum, dot, dash, underscore)
    - collapses spaces to underscore
    """
    filename = os.path.basename(filename)
    filename = filename.replace(" ", "_")
    filename = re.sub(r"[^A-Za-z0-9._-]", "", filename)
    if not filename:
        filename = "uploaded_file"
    return filename

async def save_upload_file(upload_file: UploadFile, destination: Path) -> None:
    """Save UploadFile to destination in chunks (async-friendly)."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    CHUNK_SIZE = 1024 * 1024  
    try:
        with open(destination, "wb") as buffer:
            while True:
                chunk = await upload_file.read(CHUNK_SIZE)
                if not chunk:
                    break
                buffer.write(chunk)
    finally:
        await upload_file.close()

async def invoke_rag_agent(inputs: dict):
    """
    Call rag_agent's generation/query API in a defensive way.
    Supports:
      - rag_agent.app.invoke(...)
      - rag_agent.query(...)
      - rag_agent.generate(...)
      - rag_agent.run(...)
    Handles both sync and async callables.
    """
    # candidate callables in order
    candidates = []
    if hasattr(rag_agent, "app") and hasattr(rag_agent.app, "invoke"):
        candidates.append(rag_agent.app.invoke)
    for name in ("query", "generate", "run", "ask", "invoke"):
        if hasattr(rag_agent, name):
            candidates.append(getattr(rag_agent, name))

    if not candidates:
        raise RuntimeError("No callable interface found on rag_agent (expected app.invoke or query/generate/run)")

    last_exc = None
    for fn in candidates:
        try:
            result = fn(inputs)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        except Exception as e:
            last_exc = e
            continue

    raise RuntimeError(f"All rag_agent invocation attempts failed. Last error: {last_exc}")


# FastAPI app

app = FastAPI(title="RAG Agent API", description="API for RAG Chatbot with File Upload")

class ChatRequest(BaseModel):
    question: str
    retry_count: Optional[int] = 0

class ChatResponse(BaseModel):
    answer: str

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Uploads a document and ingests it into the RAG system.
    """
    filename = secure_filename(file.filename or "uploaded_file")
    file_path = UPLOAD_DIR / filename

    try:
        await save_upload_file(file, file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    try:
        if not hasattr(rag_agent, "build_vector_store"):
            raise RuntimeError("rag_agent.build_vector_store function not found.")
        retriever = rag_agent.build_vector_store(str(file_path))
    except Exception as e:
        try:
            if file_path.exists():
                file_path.unlink()
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {e}")

    if retriever is None:
        raise HTTPException(status_code=500, detail="Failed to build retriever. Unsupported format or ingestion error.")

    try:
        if hasattr(rag_agent, "CURRENT_RETRIEVER"):
            rag_agent.CURRENT_RETRIEVER = retriever
    except Exception:
        pass

    return {"message": f"Successfully uploaded and ingested {filename}", "file_path": str(file_path)}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the ingested document.
    """
    if getattr(rag_agent, "CURRENT_RETRIEVER", None) is None and getattr(rag_agent, "RETRIEVER", None) is None:
        raise HTTPException(status_code=400, detail="No document ingested. Please upload a file first.")

    inputs = {"question": request.question, "retry_count": request.retry_count}

    try:
        result = await invoke_rag_agent(inputs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during generation: {e}")

    answer = None
    if isinstance(result, dict):
        for k in ("generation", "answer", "text", "response"):
            if k in result:
                answer = result[k]
                break
        
        if answer is None:
            gen = result.get("generations") or result.get("outputs")
            if isinstance(gen, (list, tuple)) and gen:
                first = gen[0]
                if isinstance(first, dict):
                    answer = first.get("text") or first.get("generation") or str(first)
                else:
                    answer = str(first)
    else:
        answer = str(result)

    if not answer:
        answer = str(result)

    return {"answer": answer}



from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app.mount("/static", StaticFiles(directory=str(BASE_DIR)), name="static")

@app.get("/ui")
async def serve_ui():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in project root")
    return FileResponse(index_path)


# CORS

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Run server

def kill_process_on_port(port: int):
    """Kill any process using the specified port (Windows-specific)."""
    import subprocess
    import sys
    
    try:
        # Use netstat to find process using the port
        result = subprocess.run(
            f'netstat -ano | findstr :{port}',
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0 and result.stdout:
            # Parse PID from netstat output
            lines = result.stdout.strip().split('\n')
            for line in lines:
                parts = line.split()
                if len(parts) >= 5 and 'LISTENING' in line:
                    pid = parts[-1]
                    print(f"Found process {pid} using port {port}. Killing it...")
                    subprocess.run(f'taskkill /F /PID {pid}', shell=True)
                    print(f"Process {pid} killed successfully.")
                    return True
    except Exception as e:
        print(f"Could not kill process on port {port}: {e}")
    
    return False

if __name__ == "__main__":
    import uvicorn
    
    # Kill any existing process on port 8001
    print("Checking for existing processes on port 8001...")
    kill_process_on_port(8001)
    
    try:
        print("Starting uvicorn server...")
        uvicorn.run("api:app", host="127.0.0.1", port=8001)
    except Exception as e:
        print(f"Uvicorn crashed: {e}")
        import traceback
        traceback.print_exc()