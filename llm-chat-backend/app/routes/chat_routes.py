
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from typing import Optional, List, Dict

from app.database import get_db
from app.services.chat_service import chat_service

router = APIRouter(prefix="/api", tags=["chat"])


# Request/Response Models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., description="User's message", min_length=1)
    mode: str = Field(
        default="general",
        description="Chat mode: 'general' or 'story'",
        pattern="^(general|story)$"
    )
    use_history: bool = Field(
        default=False,
        description="Whether to include last 5 messages in context"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "message": "What is artificial intelligence?",
                "mode": "general",
                "use_history": True
            }
        }


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    bot_reply: str = Field(..., description="AI-generated response")
    metadata: Dict = Field(..., description="Additional metadata about the response")

    class Config:
        json_schema_extra = {
            "example": {
                "bot_reply": "Artificial intelligence (AI) refers to...",
                "metadata": {
                    "message_id": 123,
                    "mode": "general",
                    "used_history": True,
                    "history_count": 5,
                    "timestamp": "2025-10-28T12:00:00"
                }
            }
        }


class HistoryResponse(BaseModel):
    """Response model for chat history."""
    messages: List[Dict] = Field(..., description="List of chat messages")
    total: int = Field(..., description="Total number of messages returned")


class ClearHistoryResponse(BaseModel):
    """Response model for clearing chat history."""
    deleted_count: int = Field(..., description="Number of messages deleted")
    message: str = Field(..., description="Status message")


# Endpoints
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db)
):

    try:
        # Validate mode
        if request.mode not in ["general", "story"]:
            raise HTTPException(
                status_code=400,
                detail="Invalid mode. Must be 'general' or 'story'"
            )

        # Process the message
        result = chat_service.process_message(
            db=db,
            user_message=request.message,
            mode=request.mode,
            use_history=request.use_history
        )

        return ChatResponse(**result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error in chat endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your message: {str(e)}"
        )


@router.get("/chat/history", response_model=HistoryResponse)
async def get_history(
    limit: int = 20,
    mode: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    📚 **Get Chat History**

    Retrieve recent chat messages with optional filtering.

    **Parameters:**
    - `limit`: Maximum number of messages to return (default: 20)
    - `mode`: Optional filter by chat mode ('general' or 'story')

    **Example:**
    - Get last 10 general chat messages: `/chat/history?limit=10&mode=general`
    - Get last 20 messages (any mode): `/chat/history?limit=20`
    """
    try:
        if mode and mode not in ["general", "story"]:
            raise HTTPException(
                status_code=400,
                detail="Invalid mode. Must be 'general' or 'story'"
            )

        messages = chat_service.get_chat_history(
            db=db,
            limit=limit,
            mode=mode
        )

        return HistoryResponse(
            messages=messages,
            total=len(messages)
        )

    except Exception as e:
        print(f"❌ Error in get_history endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while retrieving chat history: {str(e)}"
        )


@router.delete("/chat/history", response_model=ClearHistoryResponse)
async def clear_history(
    mode: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    🗑️ **Clear Chat History**

    Delete chat messages from the database.

    **Parameters:**
    - `mode`: Optional filter by chat mode ('general' or 'story')
      - If provided, only deletes messages from that mode
      - If not provided, deletes ALL messages

    **Example:**
    - Clear only general chat: `/chat/history?mode=general`
    - Clear all messages: `/chat/history`
    """
    try:
        if mode and mode not in ["general", "story"]:
            raise HTTPException(
                status_code=400,
                detail="Invalid mode. Must be 'general' or 'story'"
            )

        deleted_count = chat_service.clear_chat_history(
            db=db,
            mode=mode
        )

        mode_msg = f" from {mode} mode" if mode else ""
        return ClearHistoryResponse(
            deleted_count=deleted_count,
            message=f"Successfully deleted {deleted_count} messages{mode_msg}"
        )

    except Exception as e:
        print(f"❌ Error in clear_history endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while clearing chat history: {str(e)}"
        )
