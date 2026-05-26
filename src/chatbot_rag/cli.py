"""Typer CLI: ingest documents and chat (RAG or ReAct agent)."""

from __future__ import annotations

import asyncio
from typing import List

import typer
from llama_index.core.llms import ChatMessage
from workflows.events import StopEvent

from chatbot_rag.agent import build_react_agent
from chatbot_rag.engine import build_context_chat_engine, index_has_vectors, load_index
from chatbot_rag.ingest import run_ingest

app = typer.Typer(help="Local vector-RAG chatbot (Ollama + Chroma + LlamaIndex).")


def _format_stop_result(stop_event: StopEvent) -> str:
    out = stop_event.result
    if out is None:
        return ""
    response = getattr(out, "response", None)
    if response is not None:
        content = getattr(response, "content", None)
        if content is not None:
            return str(content)
    return str(out)


def _run_agent_turn(
    agent,
    user_text: str,
    history: List[ChatMessage],
    *,
    max_iterations: int = 12,
) -> str:
    async def _go() -> str:
        handler = agent.run(
            user_msg=user_text,
            chat_history=history,
            max_iterations=max_iterations,
        )
        result = await handler
        if not isinstance(result, StopEvent):
            return str(result)
        return _format_stop_result(result)

    return asyncio.run(_go())


@app.command("ingest")
def ingest_command() -> None:
    """Load files from the data directory and build the Chroma index."""
    try:
        raise SystemExit(run_ingest())
    except (FileNotFoundError, ValueError) as e:
        typer.secho(str(e), err=True, fg=typer.colors.RED)
        raise SystemExit(1)
    except Exception as e:
        msg = str(e).lower()
        if "failed to connect" in msg or "connection" in msg:
            typer.secho(
                "Cannot reach Ollama. Install and start Ollama, then pull models "
                "(see README): https://ollama.com/download",
                err=True,
                fg=typer.colors.RED,
            )
            raise SystemExit(1)
        raise


@app.command("chat")
def chat_command(
    agent: bool = typer.Option(
        False,
        "--agent",
        help="Use a ReAct agent with a document search tool (agentic RAG).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose agent / workflow logging.",
    ),
) -> None:
    """Chat with your indexed documents (run `ingest` first)."""
    if not index_has_vectors():
        typer.secho(
            "No vectors in Chroma. Run: python -m chatbot_rag ingest",
            err=True,
            fg=typer.colors.YELLOW,
        )
        raise SystemExit(1)

    if agent:
        react = build_react_agent(verbose=verbose)
        history: List[ChatMessage] = []
        typer.echo("ReAct agent mode. Type 'exit' or 'quit' to stop.\n")
        while True:
            try:
                user_in = typer.prompt("You", default="").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo()
                break
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit"):
                break
            answer = _run_agent_turn(react, user_in, history)
            typer.echo(f"Assistant: {answer}\n")
            history.append(ChatMessage(role="user", content=user_in))
            history.append(ChatMessage(role="assistant", content=answer))
        return

    index = load_index()
    chat_engine = build_context_chat_engine(index)
    typer.echo("RAG chat mode. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_in = typer.prompt("You", default="").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if not user_in:
            continue
        if user_in.lower() in ("exit", "quit"):
            break
        response = chat_engine.chat(user_in)
        typer.echo(f"Assistant: {response.response}\n")
