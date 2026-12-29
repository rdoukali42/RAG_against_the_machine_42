"""Pydantic models for RAG datasets and search results."""

from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """Locate a character range in a project-relative source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question, generating an ID only when one is missing."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str

    @model_validator(mode="before")
    @classmethod
    def reject_answer_fields(cls, data: object) -> object:
        """Prevent invalid answered records from falling back to this type."""
        if cls is UnansweredQuestion and isinstance(data, dict):
            if "sources" in data or "answer" in data:
                raise ValueError("Answer fields require an AnsweredQuestion")
        return data


class AnsweredQuestion(UnansweredQuestion):
    """Attach the reference sources and answer to a question."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Group answered or unanswered questions in their original order."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Keep the original question and its sources in retrieval order."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """Group search results with the requested number of hits per question."""

    search_results: list[MinimalSearchResults]
    k: int
