import asyncio
import json
import logging
import os

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain.chat_models import init_chat_model
from langsmith import traceable
from pydantic import BaseModel, Field

import flow
import mcp_client
from evaluation import evaluate_agent
from jev_decision import safe_interpret_answer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Restaurant Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Message] = Field(default_factory=list)
    state: dict | None = None  # echo back the `state` from the last response


class ChatResponse(BaseModel):
    # Jev is the agent: source, available, understood, reply, tool_calls, next_question
    jev: dict
    state: dict  # send this back with the next request


@traceable(name="Jev Agent Turn", run_type="chain")
async def run_turn(req: ChatRequest) -> ChatResponse:
    history = [m.model_dump() for m in req.history]
    # Retries the MCP server if it was unreachable; off the event loop as waking it is slow.
    await asyncio.to_thread(flow.connect)
    state = flow.current_state(req.state)

    # Jev reads the user's answer to the question it asked last turn.
    asked = flow.question_for(state)
    clicked = flow.match_label(asked, req.message)
    if clicked is not None:
        # An exact button click is unambiguous; Jev is only needed for free text.
        jev_result = {"choice": clicked, "confidence": 1.0, "available": True}
    else:
        jev_result = await safe_interpret_answer(
            {**asked, "intents": flow.INTENTS}, req.message, history
        )
    if clicked is not None:
        method = "button"
        choice = clicked
    elif jev_result["available"]:
        method = "jev"
        choice = jev_result["choice"]
    else:
        method = "fallback"
        choice = flow.match_label(asked, req.message)

    # The decision drives the tools and the reply; no other model is involved.
    try:
        advance = flow.step(state, choice)
    except Exception:
        logger.exception("Tool call failed")
        advance = {
            "state": state,
            "tools": [],
            "reply": "Sorry, I couldn't reach the restaurant service. Please try again in a minute.",
            "notice": None,
        }

    new_state = advance["state"]
    next_question = flow.question_for(new_state)
    if advance["notice"]:
        next_question["text"] = f"{advance['notice']} {next_question['text']}"

    return ChatResponse(
        jev={
            "source": "Jev",
            "available": jev_result["available"],
            "understood": {
                "question_id": asked["id"],
                "choice": choice,
                "confidence": jev_result["confidence"],
                "method": method,
            },
            "reply": advance["reply"],
            "tool_calls": advance["tools"],
            "next_question": next_question,
        },
        state=new_state,
    )


GEMINI_PROMPT = """You are a friendly restaurant assistant who speaks right after Jev, the main agent. Jev has already read the user's answer, run any tool and shown its result and the next question, so do not repeat the lists, details or the question.

Write one or two short, warm, conversational sentences that add something useful to what Jev just did. Use only the facts given below; never invent restaurant information. If the user asked something Jev could not handle, answer it briefly only if the facts below allow it, otherwise say it is outside what you can help with."""

gemini = init_chat_model(os.getenv("MODEL", "google_genai:gemini-3.5-flash-lite"))


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content) if content is not None else ""


@traceable(name="Gemini Follow-up", run_type="chain")
async def gemini_follow_up(req: ChatRequest, jev: dict) -> dict:
    facts = {
        "user_said": req.message,
        "jev_understood": jev["understood"]["choice"],
        "jev_reply": jev["reply"],
        "tool_results": jev["tool_calls"],
        "next_question_for_user": jev["next_question"]["text"],
    }
    messages = [{"role": "system", "content": GEMINI_PROMPT}]
    messages += [m.model_dump() for m in req.history]
    messages.append({"role": "user", "content": "Facts: " + json.dumps(facts, ensure_ascii=False)})
    result = await gemini.ainvoke(messages)
    return {"source": "Google Gemini", "reply": _text(result.content)}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    return await run_turn(req)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Jev answers first (event "jev"); Gemini's follow-up comes after it (event "gemini")."""

    def line(event: dict) -> str:
        return json.dumps(event) + chr(10)

    async def events():
        turn = await run_turn(req)
        yield line({"type": "jev", "jev": turn.jev, "state": turn.state})
        try:
            yield line({"type": "gemini", "gemini": await gemini_follow_up(req, turn.jev)})
        except Exception:
            logger.exception("Gemini follow-up failed")
            yield line({"type": "error", "detail": "Gemini could not add a follow-up."})

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/evaluate")
async def evaluate(judge: bool = True, scenario: list[str] | None = None):
    """Run the scripted evaluation scenarios against the agent and return scores."""
    return await evaluate_agent(use_judge=judge, names=scenario)


@app.get("/health")
async def health():
    # Shows whether the MCP server is connected, without revealing its address.
    await asyncio.to_thread(flow.connect)
    return {
        "status": "ok",
        "mcp_url_set": bool(mcp_client.URL),
        "mcp_tools": sorted(mcp_client.TOOLS),
    }
