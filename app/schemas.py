from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class TranscriptionCreate(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = Field(min_length=1)
    language: str = "auto"
    duration_sec: float = Field(default=0.0, ge=0)


class TranscriptionUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    text: str | None = None
    language: str | None = None


class TranscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    text: str
    language: str
    duration_sec: float
    created_at: datetime
    updated_at: datetime


class TranscriptionList(BaseModel):
    total: int
    items: list[TranscriptionOut]
