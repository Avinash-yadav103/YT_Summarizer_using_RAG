"""
Launcher for the FastAPI backend.

Usage:
    python scripts/run_backend.py
"""
import uvicorn

from app.config import get_settings
from app.utils.helpers import setup_logging


def main() -> None:
    setup_logging()
    s = get_settings()
    uvicorn.run(
        "app.main:app",
        host=s.backend_host,
        port=s.backend_port,
        reload=s.backend_reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
