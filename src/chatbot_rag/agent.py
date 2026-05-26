"""ReAct agent with a retrieval (query engine) tool — optional agentic RAG."""

from __future__ import annotations

from llama_index.core import Settings
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import QueryEngineTool

from chatbot_rag.engine import configure_models, load_index
from chatbot_rag.settings import SIMILARITY_TOP_K


def build_react_agent(verbose: bool = False) -> ReActAgent:
    configure_models()
    index = load_index()
    query_engine = index.as_query_engine(similarity_top_k=SIMILARITY_TOP_K)

    query_tool = QueryEngineTool.from_defaults(
        query_engine=query_engine,
        name="knowledge_base",
        description=(
            "Search the user's local document index. "
            "Input should be a clear question or keywords to find relevant passages."
        ),
    )

    return ReActAgent(
        tools=[query_tool],
        llm=Settings.llm,
        verbose=verbose,
        system_prompt=(
            "You are a helpful assistant. For factual questions about the user's documents, "
            "call the knowledge_base tool. After you have enough context, answer concisely."
        ),
    )
