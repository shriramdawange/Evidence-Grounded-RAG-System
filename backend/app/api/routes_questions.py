from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app import services
from app.errors import AppError
from app.security.auth import Principal, current_principal

router = APIRouter(prefix="/api", tags=["questions"])


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=50)


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=1000)


@router.post("/questions")
def ask(body: QuestionRequest, principal: Principal = Depends(current_principal)):
    return services.answer_question(principal.user_id, body.question, body.document_ids)


@router.get("/answers/{answer_id}")
def get_answer(answer_id: str, principal: Principal = Depends(current_principal)):
    answer = services.get_answer_view(principal.user_id, answer_id)
    if answer is None:
        raise AppError("Answer not found.", 404)
    return answer


@router.post("/answers/{answer_id}/feedback", status_code=201)
def feedback(answer_id: str, body: FeedbackRequest, principal: Principal = Depends(current_principal)):
    fid = services.record_feedback(principal.user_id, answer_id, body.rating, body.comment)
    return {"id": fid}
