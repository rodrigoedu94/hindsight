"""Wire fields required from the two canary health endpoints."""

from pydantic import BaseModel


class ApiHealth(BaseModel):
    status: str
    database: str


class Dataplane(BaseModel):
    status: str
    url: str


class PanelHealth(BaseModel):
    status: str
    service: str
    dataplane: Dataplane
