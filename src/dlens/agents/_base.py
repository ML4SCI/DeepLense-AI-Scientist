from pydantic import BaseModel, Field
from pydantic_ai import Agent, AgentRunResultEvent, AgentStreamEvent
from pydantic_ai.messages import (
    BaseToolCallPart,
    FinalResultEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ThinkingPart,
)
from typing import Optional, Any, Callable, AsyncIterator, Literal
import contextlib
import textwrap
from loguru import logger
from dlens.memory import InMemorySessionStore


class InputSchema(BaseModel):
    """Input schema for the agent."""


class OutputSchema(BaseModel):
    """Output schema for the agent."""

    reasoning: str = Field(description="The reasoning process of the agent.")


class BaseAgentConfig(BaseModel):
    name: str = Field(description="The name of the agent.")
    description: str = Field(description="The description of the agent.")
    custom_system_prompt: Optional[str] = None
    model: Any
    max_history_messages: int = Field(default=10, ge=1, strict=True)
    debug: bool = False


# Use DLensBaseAgent for stateless agents (sub-agents in deterministic workflows, single-turn agents, or agent-as-tool).
# Use DLensConversationalAgent for conversational agents with session memory.
class DLensBaseAgent:
    def __init__(
        self,
        *,
        config: BaseAgentConfig,
        deps_type: Any | None = None,
        output_type: Any | None = str,
        register_tools: Callable | None = None,
        **agent_kwargs: Any,
    ):
        self.config = config

        system_prompt = self._build_system_prompt(
            custom_prompt=config.custom_system_prompt
        )
        if self.config.debug:
            logger.debug(f"System prompt: {system_prompt}")

        if "retries" in agent_kwargs:
            retries = agent_kwargs["retries"]
            if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
                raise ValueError(
                    f"retries must be a non-negative integer, got {retries!r}"
                )
        self._agent = Agent(
            model=config.model,
            deps_type=deps_type,
            output_type=output_type,
            system_prompt=system_prompt,
            **agent_kwargs,
        )

        if register_tools:
            register_tools(self._agent)

    def _build_system_prompt(self, custom_prompt: Optional[str] = None) -> str:
        """Build the system prompt for the agent."""
        base_prompt = textwrap.dedent(f"""
            You are {self.config.name}, a specialized agent in the DLens (DeepLense AI Scientist) framework.

            Your purpose: {self.config.description}

            You are part of a multi-agent system for autonomous scientific workflows.
            Your responses should be precise, structured, and follow the defined output schema.

            Key principles:
            - Be concise and focused on your specific task
            - Provide clear explanations for your decisions
            - Flag uncertainties or edge cases in warnings
            - Suggest logical next steps when appropriate
            - Use available tools when needed to accomplish your task

            Output ONLY valid JSON, with double quotes, no trailing commas, no markdown fences, no extra commentary.
        """).strip()

        if custom_prompt:
            custom_block = textwrap.dedent(f"""
                Additional instructions:
                {custom_prompt}
            """).strip()
            return f"{base_prompt}\n\n{custom_block}"

        return base_prompt

    async def arun(
        self,
        query: str | InputSchema,
        *,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Run the agent on a user query.
        """
        if isinstance(query, InputSchema):
            query = query.model_dump_json()
        else:
            query = str(query)
        return await self._agent.run(query, deps=deps, **kwargs)

    async def _arun_stream_events(
        self,
        query: str,
        *,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AgentStreamEvent | AgentRunResultEvent]:
        """
        Stream raw LLM events (thinking, text deltas, tool calls) as they occur (Buffered).
        Use this for custom streaming handling.

        # Refer to https://ai.pydantic.dev/api/messages/ and use this method for UI streaming. The arun_stream is only for logging and not for UI streaming.
        """
        async with self._agent.run_stream_events(query, deps=deps, **kwargs) as events:
            async for event in events:
                yield event

    async def arun_stream(
        self,
        query: str | InputSchema,
        *,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Stream agent execution with event logging and return final result.
        Stream Format (From Pydantic AI Docs):
        ModelResponseStreamEvent = [PartStartEvent | PartDeltaEvent | PartEndEvent | FinalResultEvent]
        """
        last_event = None
        result = None

        logger.info(f"[QUERY] {query}\n")

        if isinstance(query, InputSchema):
            query = query.model_dump_json()
        else:
            query = str(query)

        # Use run_stream to get both streaming events and final result
        async with contextlib.aclosing(
            self._arun_stream_events(query, deps=deps, **kwargs)
        ) as events:
            async for event in events:
                last_event = (
                    event  # explicitly store the last event to avoid race condition
                )

                # Stream through all events
                if isinstance(event, PartStartEvent):
                    logger.info(f"[STARTED] {event.part.__class__.__name__}\n")

                if isinstance(event, PartEndEvent):
                    if isinstance(event.part, ThinkingPart):
                        if event.part.content:
                            logger.info(f"[THINKING]\n{event.part.content}\n")
                    elif isinstance(event.part, TextPart):
                        if event.part.content:
                            logger.info(f"[TEXT]\n{event.part.content}\n")
                    elif isinstance(event.part, BaseToolCallPart):
                        logger.info(
                            f"[TOOL CALL INVOKED]\nTool: {event.part.tool_name}\n"
                        )
                        if self.config.debug:
                            logger.info(
                                f"[TOOL CALL ARGUMENTS] {event.part.args_as_json_str()}\n"
                            )

                # Capture the final result
                if isinstance(event, FinalResultEvent):
                    logger.info("[RUN COMPLETE]")

        if isinstance(last_event, AgentRunResultEvent):
            result = last_event.result
        if result:
            logger.info("[COMPLETE, RESULT OBTAINED]")

        return result

    def __getattr__(self, name: str):
        # Forward access to underlying Agent attributes (tools, name, etc.)
        # Read `_agent` from the instance dict: before `__init__` sets it (as in
        # `copy.copy`, or a subclass reading an attribute before calling
        # `super().__init__()`), `self._agent` would re-enter `__getattr__` and
        # recurse until RecursionError.
        try:
            agent = self.__dict__["_agent"]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from None
        return getattr(agent, name)


# Base agent for user-facing conversational agents.
# To-Do:
# 1. Implement stream support
# 2. Set max_history_messages dynamically based on the model's context window.
class DLensConversationalAgent(DLensBaseAgent):
    """Extended base agent with conversation memory support."""

    def __init__(
        self,
        *,
        config: BaseAgentConfig,
        deps_type: Any | None = None,
        output_type: Any | None = str,
        register_tools: Callable | None = None,
        **agent_kwargs: Any,
    ):
        super().__init__(
            config=config,
            deps_type=deps_type,
            output_type=output_type,
            register_tools=register_tools,
            **agent_kwargs,
        )
        self._session_store = InMemorySessionStore(
            max_messages_per_session=config.max_history_messages
        )
        # A session can have only one request (or decision in subclasses) in flight.
        self._in_progress: dict[str, Literal["arun", "decision"]] = {}
        self._in_progress_tokens: dict[str, object] = {}

    def _acquire_session_guard(
        self,
        session_id: Optional[str],
        operation: Literal["arun", "decision"] = "arun",
    ) -> Optional[object]:
        """Acquire the per-session in-flight guard and return an ownership token."""
        if not session_id:
            return None
        current = self._in_progress.get(session_id)
        if current == "arun":
            raise RuntimeError("A request for this session is already in progress.")
        if current == "decision":
            raise RuntimeError("A decision for this session is already in progress.")
        token = object()
        self._in_progress[session_id] = operation
        self._in_progress_tokens[session_id] = token
        return token

    def _release_session_guard(
        self, session_id: Optional[str], token: Optional[object]
    ) -> None:
        """Release the session guard only if ``token`` still owns it."""
        if not session_id or token is None:
            return
        if self._in_progress_tokens.get(session_id) is token:
            self._in_progress_tokens.pop(session_id, None)
            self._in_progress.pop(session_id, None)

    def create_session(self) -> str:
        """Create a new conversation session."""
        return self._session_store.create_session()

    def _resolve_message_history(
        self, session_id: Optional[str], kwargs: dict[str, Any]
    ) -> Any:
        if session_id:
            if "message_history" in kwargs:
                raise ValueError(
                    "Cannot pass 'message_history' together with 'session_id'; "
                    "the session supplies the history."
                )
            return self._session_store.get_history(session_id)
        return kwargs.pop("message_history", None)

    async def _arun_unguarded(
        self,
        query: str | InputSchema,
        *,
        session_id: Optional[str] = None,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        if isinstance(query, InputSchema):
            query = query.model_dump_json()
        else:
            query = str(query)

        message_history = self._resolve_message_history(session_id, kwargs)

        result = await self._agent.run(
            query, deps=deps, message_history=message_history, **kwargs
        )

        if session_id:
            self._session_store.add_messages(session_id, result.new_messages())

        return result

    async def arun(
        self,
        query: str | InputSchema,
        *,
        session_id: Optional[str] = None,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Run the agent with conversation memory.

        Args:
            query: User input
            session_id: Session ID for conversation continuity (None = stateless)
            deps: Runtime dependencies
        """
        token = self._acquire_session_guard(session_id)
        try:
            return await self._arun_unguarded(
                query, session_id=session_id, deps=deps, **kwargs
            )
        finally:
            self._release_session_guard(session_id, token)

    async def _stream_events_unguarded(
        self,
        query: str | InputSchema,
        *,
        session_id: Optional[str] = None,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AgentStreamEvent | AgentRunResultEvent]:
        if isinstance(query, InputSchema):
            query = query.model_dump_json()
        else:
            query = str(query)

        message_history = self._resolve_message_history(session_id, kwargs)

        async with self._agent.run_stream_events(
            query, deps=deps, message_history=message_history, **kwargs
        ) as events:
            async with contextlib.aclosing(events) as aevents:
                async for event in aevents:
                    if session_id and isinstance(event, AgentRunResultEvent):
                        self._session_store.add_messages(
                            session_id, event.result.new_messages()
                        )
                    yield event

    async def _arun_stream_events(
        self,
        query: str | InputSchema,
        *,
        session_id: Optional[str] = None,
        deps: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AgentStreamEvent | AgentRunResultEvent]:
        token = self._acquire_session_guard(session_id)
        try:
            async with contextlib.aclosing(
                self._stream_events_unguarded(
                    query, session_id=session_id, deps=deps, **kwargs
                )
            ) as events:
                async for event in events:
                    if session_id and isinstance(event, AgentRunResultEvent):
                        self._release_session_guard(session_id, token)
                    yield event
        finally:
            self._release_session_guard(session_id, token)

    def clear_session(self, session_id: str) -> None:
        """Clear conversation history for a session."""
        if session_id in self._in_progress:
            raise RuntimeError(
                "Cannot clear a session while a request or decision is in progress."
            )
        self._session_store.clear_session(session_id)


# Abstract Base Agent for any static workflow that takes an input schema and returns an output schema
# Only has an arun method that takes in input schema and returns output schema
# Everything else is dependency injected in the constructor


class AbstractInputSchema(BaseModel):
    """Input schema for the abstract agent."""


class AbstractOutputSchema(BaseModel):
    """Output schema for the abstract agent."""


class AbstractBaseAgent[AbstractInputSchema, AbstractOutputSchema]:
    def __init__(
        self, input_schema: AbstractInputSchema, output_schema: AbstractOutputSchema
    ):
        self.input_schema = input_schema
        self.output_schema = output_schema

    def arun(self, input: AbstractInputSchema) -> AbstractOutputSchema:
        """Run the agent on the input schema and return the output schema."""
        return self.output_schema
