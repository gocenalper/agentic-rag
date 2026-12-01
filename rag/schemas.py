from pydantic import BaseModel, Field

class DocumentGrade(BaseModel):
    relevant: bool = Field(
        description="Whether the document is relevant to the question."
    )

    reason: str = Field(
        description="A brief explanation of the relevance decision."
    )