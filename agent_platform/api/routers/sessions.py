"""Session query endpoints."""

from fastapi import APIRouter, HTTPException, Query


router = APIRouter(
    prefix="/sessions",
    tags=["Sessions"],
)


DEMO_SESSIONS = {
    "session-001": {
        "session_id": "session-001",
        "title": "Python Learning",
    },
    "session-002": {
        "session_id": "session-002",
        "title": "AI Agent Learning",
    },
    "session-003": {
        "session_id": "session-003",
        "title": "FastAPI Learning",
    },
}


@router.get("")
async def list_sessions(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
):
    sessions = list(DEMO_SESSIONS.values())

    return {
        "total": len(sessions),
        "offset": offset,
        "limit": limit,
        "items": sessions[offset:offset + limit],
    }


@router.get("/{session_id}")
async def get_session(session_id: str):

    session = DEMO_SESSIONS.get(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found.",
        )

    return session
