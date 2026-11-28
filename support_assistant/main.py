from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel

try:
    from support_assistant.graph_pipeline import AssistantResponse, run_assistant
    from support_assistant.ingest import get_or_build_collection
except ModuleNotFoundError:
    from graph_pipeline import AssistantResponse, run_assistant
    from ingest import get_or_build_collection


class AskRequest(BaseModel):
    query: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_or_build_collection()
    yield


app = FastAPI(title="Zepto Support Assistant", lifespan=lifespan)


@app.post("/ask", response_model=AssistantResponse)
def ask_endpoint(payload: AskRequest) -> AssistantResponse:
    return run_assistant(payload.query)
