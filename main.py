"""Root FastAPI entrypoint for Vercel and ASGI servers."""

from src.api import app

__all__ = ["app"]
