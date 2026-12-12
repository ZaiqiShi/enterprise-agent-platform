"""FastAPI application entry point."""

from fastapi import FastAPI

from agent_platform.api.routers import sessions, chat


app = FastAPI(
    title="Enterprise Agent Platform",
    description="HTTP API for the Agent platform",
    version="0.1.0",
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": "enterprise-agent-platform",
        "status": "running",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
    }


app.include_router(
    sessions.router,
    prefix="/api/v1",
)

app.include_router(
    chat.router,
    prefix="/api/v1",
)
