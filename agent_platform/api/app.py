"""FastAPI application entry point."""

from fastapi import FastAPI


app = FastAPI(
    title="Enterprise Agent Platform",
    description="HTTP API for the Agent platform",
    version="0.1.0",
)


@app.get("/")
async def root() -> dict[str, str]:
    """Return basic service information."""

    return {
        "service": "enterprise-agent-platform",
        "status": "running",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    """Basic application liveness endpoint."""

    return {
        "status": "ok",
    }
