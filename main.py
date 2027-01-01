"""Root FastAPI entrypoint for Vercel and ASGI servers."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api import FRONTEND_DIR, router


app = FastAPI(
    title="Indian Home Sale Price Prediction API (PIN Code + INR)",
    description="REST API for predicting Indian house prices by 6-digit PIN code and state in INR.",
    version="3.0.0",
)

app.include_router(router)

if not FRONTEND_DIR.exists():
    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
