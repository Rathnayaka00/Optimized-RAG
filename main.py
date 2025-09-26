# main.py
from fastapi import FastAPI
from dotenv import load_dotenv
import os

from routes import router

load_dotenv()

app = FastAPI()

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)