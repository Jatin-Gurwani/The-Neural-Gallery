"""
The Neural Gallery — Main Application Entry Point
===================================================
A high-performance, multi-page educational platform for Deep Learning & GenAI.
Built with FastAPI, Jinja2, D3.js, and Canvas API.
"""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pathlib import Path
from pydantic import BaseModel
import os
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# ─── App Configuration ────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="The Neural Gallery",
    description="Interactive Deep Learning & GenAI Educational Platform",
    version="1.0.0",
)

# Mount static assets (CSS, JS, images)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Jinja2 template engine
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ─── Navigation Metadata ─────────────────────────────────────────────────────

NAV_ITEMS = [
    {"id": "ann",          "label": "ANN",          "subtitle": "Foundations",       "icon": "⬡", "href": "/ann"},
    {"id": "cnn",          "label": "CNN",          "subtitle": "Computer Vision",   "icon": "◧", "href": "/cnn"},
    {"id": "lstm",         "label": "LSTM",         "subtitle": "Sequence Memory",   "icon": "⇶", "href": "/lstm"},
    {"id": "transformers", "label": "Transformers", "subtitle": "Attention",         "icon": "⊛", "href": "/transformers"},
    {"id": "diffusion",    "label": "Diffusion",    "subtitle": "Generative AI",     "icon": "◉", "href": "/diffusion"},
    {"id": "rag",          "label": "RAG",          "subtitle": "Retrieval-Aug Gen", "icon": "⊞", "href": "/rag"},
]


def _ctx(page_id: str, title: str, description: str) -> dict:
    """Build the common template context for every page (excluding request)."""
    return {
        "nav_items": NAV_ITEMS,
        "active_page": page_id,
        "page_title": title,
        "page_description": description,
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Landing / hero page."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context=_ctx("home", "The Neural Gallery", "Explore Deep Learning & GenAI through interactive visualizations"),
    )


@app.get("/ann", response_class=HTMLResponse)
async def ann(request: Request):
    """Artificial Neural Networks — Foundations."""
    return templates.TemplateResponse(
        request=request,
        name="ann.html",
        context=_ctx("ann", "Artificial Neural Networks", "Explore the foundational building blocks of deep learning"),
    )


@app.get("/cnn", response_class=HTMLResponse)
async def cnn(request: Request):
    """Convolutional Neural Networks — Computer Vision."""
    return templates.TemplateResponse(
        request=request,
        name="cnn.html",
        context=_ctx("cnn", "Convolutional Neural Networks", "See how kernels detect features in images"),
    )


@app.get("/lstm", response_class=HTMLResponse)
async def lstm(request: Request):
    """Long Short-Term Memory — Sequence Memory."""
    return templates.TemplateResponse(
        request=request,
        name="lstm.html",
        context=_ctx("lstm", "Long Short-Term Memory", "Understand how networks remember sequences"),
    )


@app.get("/transformers", response_class=HTMLResponse)
async def transformers(request: Request):
    """Transformers — Self-Attention Mechanism."""
    return templates.TemplateResponse(
        request=request,
        name="transformers.html",
        context=_ctx("transformers", "Transformers", "Visualize the self-attention mechanism"),
    )


@app.get("/diffusion", response_class=HTMLResponse)
async def diffusion(request: Request):
    """Diffusion Models — Generative AI."""
    return templates.TemplateResponse(
        request=request,
        name="diffusion.html",
        context=_ctx("diffusion", "Diffusion Models", "Watch noise transform into images step-by-step"),
    )


@app.get("/rag", response_class=HTMLResponse)
async def rag(request: Request):
    """Retrieval-Augmented Generation."""
    return templates.TemplateResponse(
        request=request,
        name="rag.html",
        context=_ctx("rag", "Retrieval-Augmented Generation", "See how LLMs retrieve and use knowledge"),
    )

# ─── Chatbot API ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    page_id: str

@app.post("/api/chat")
async def chat_api(req: ChatRequest):
    """Chatbot endpoint using Google Gemini to provide conceptual clarifications."""
    msg = req.message
    page = req.page_id
    
    if not GEMINI_AVAILABLE:
        return {"reply": "Error: google-genai is not installed. Please install it to enable the chatbot."}
        
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
         return {"reply": "I'm the Neural Gallery Assistant. I need a GEMINI_API_KEY environment variable to use the Gemini model. For now: " + msg}
         
    try:
        client = genai.Client(api_key=api_key)
        
        system_instruction = f"You are the Neural Gallery Assistant, an educational AI guiding a user who is currently on the '{page}' page of a Deep Learning & GenAI platform. Explain concepts clearly, briefly, and engagingly. Limit your responses to 2-3 short paragraphs at most."
        
        response = client.models.generate_content(
            model='gemini-3.0-flash-lite',
            contents=msg,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            ),
        )
        return {"reply": response.text}
    except Exception as e:
        logging.error(f"Gemini API Error: {e}")
        return {"reply": "Sorry, I'm having trouble connecting to my neural brain right now."}
