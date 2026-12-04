"""Programmatic ADK Runner entrypoint wiring persistent sessions and memory services."""

from __future__ import annotations

import asyncio
import sys

from google.adk import Runner
from google.genai import types

from clusterguard.agent import build_app
from clusterguard.config import ClusterGuardSettings, get_settings
from clusterguard.memory.async_memory import build_memory_service, build_session_service


def create_runner(settings: ClusterGuardSettings | None = None) -> Runner:
    """Creates an ADK ``Runner`` backed by persistent session and memory services."""
    cfg = settings or get_settings()
    adk_app = build_app(cfg)
    return Runner(
        app=adk_app,
        session_service=build_session_service(cfg),
        memory_service=build_memory_service(cfg),
    )


async def run_single_turn(
    prompt: str,
    *,
    user_id: str = "operator_demo",
    session_id: str = "session_demo_01",
) -> str:
    """Executes one conversational turn against ClusterGuard and returns the text reply."""
    settings = get_settings()
    runner = create_runner(settings)

    existing = await runner.session_service.get_session(
        app_name=settings.app_name,
        user_id=user_id,
        session_id=session_id,
    )
    if existing is None:
        await runner.session_service.create_session(
            app_name=settings.app_name,
            user_id=user_id,
            session_id=session_id,
        )

    message = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    chunks: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    chunks.append(part.text)

    # Flush any background async memory consolidation tasks cleanly before exit.
    for plugin in runner.app.plugins if getattr(runner, "app", None) else []:
        consolidator = getattr(plugin, "memory_consolidator", None)
        if consolidator is not None:
            await consolidator.flush()

    return "\n".join(chunks).strip()


def main() -> None:
    """CLI entrypoint for quick single-turn execution."""
    prompt = " ".join(sys.argv[1:]).strip() or (
        "Audit atlas-train-west for low MFU and idle GPU workloads, and recommend safe FinOps actions."
    )
    response = asyncio.run(run_single_turn(prompt))
    print(response)


if __name__ == "__main__":
    main()
