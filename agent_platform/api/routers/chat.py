"""Chat request preview endpoints."""

from fastapi import APIRouter, HTTPException


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post("/preview")
async def preview_chat(
    payload: dict[str, str],
) -> dict[str, str]:

    message = payload.get("message", "").strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message must not be empty.",
        )

    return {
        "message": message,
        "mode": "preview",
    }
