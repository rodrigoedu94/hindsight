"""
Unified API module for Hindsight.

Provides both HTTP REST API and MCP (Model Context Protocol) server.
"""

import logging
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from hindsight_api.engine.memory_engine import MemoryEngine

if TYPE_CHECKING:
    from .mcp import MCPServers

logger = logging.getLogger(__name__)


def _prepare_mcp(memory: MemoryEngine, enabled: bool) -> "MCPServers | None":
    """Register the effective mount before the lifespan starts the engine."""
    if not enabled:
        if isinstance(memory, MemoryEngine):
            memory._register_api_mount()
        return None
    try:
        from .mcp import MCP_AUTH_TOKEN, create_mcp_servers

        servers = create_mcp_servers(memory=memory)
    except ImportError as e:
        logger.error(f"MCP server requested but dependencies not available: {e}")
        logger.error("Install with: pip install hindsight-api[mcp]")
        raise

    if isinstance(memory, MemoryEngine):
        memory._register_api_mount("static_mcp" if MCP_AUTH_TOKEN else "tenant_mcp")
    return servers


@asynccontextmanager
async def _memory_lifespan(memory: MemoryEngine, *, initialize: bool, http: bool):
    """A combined app uses the HTTP lifespan. Standalone MCP shares the same Oracle engine."""
    if isinstance(memory, MemoryEngine) and memory._oracle_start_lock is not None:
        async with memory._oracle_api_lifespan(initialize=initialize):
            yield
        return
    if http and initialize:
        await memory.initialize()
    yield
    if http:
        await memory.close()


def create_app(
    memory: MemoryEngine,
    http_api_enabled: bool = True,
    mcp_api_enabled: bool = False,
    mcp_mount_path: str = "/mcp",
    initialize_memory: bool = True,
) -> FastAPI:
    """
    Create and configure the unified Hindsight API application.

    Args:
        memory: MemoryEngine instance (already initialized with required parameters).
                Migrations are controlled by the MemoryEngine's run_migrations parameter.
        http_api_enabled: Whether to enable HTTP REST API endpoints (default: True)
        mcp_api_enabled: Whether to enable MCP server (default: False)
        mcp_mount_path: Path to mount MCP server (default: /mcp)
        initialize_memory: Whether to initialize memory system on startup (default: True)

    Returns:
        Configured FastAPI application with enabled APIs

    Example:
        # HTTP only
        app = create_app(memory)

        # MCP only
        app = create_app(memory, http_api_enabled=False, mcp_api_enabled=True)

        # Both HTTP and MCP
        app = create_app(memory, mcp_api_enabled=True)
    """
    mcp_servers = _prepare_mcp(memory, mcp_api_enabled)

    # Import and create HTTP API if enabled
    if http_api_enabled:
        from .http import create_app as create_http_app

        app = create_http_app(memory=memory, initialize_memory=initialize_memory)
        logger.info("HTTP REST API enabled")
    else:
        # Create minimal FastAPI app
        app = FastAPI(title="Hindsight API", version="0.0.7")
        logger.info("HTTP REST API disabled")

    # Add MCP middleware and chain its lifespan if enabled
    if mcp_servers is not None:
        from .mcp import MCPMiddleware

        # Store the original lifespan
        original_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def chained_lifespan(app_instance: FastAPI):
            """Validate standalone Oracle before any MCP server reports readiness."""
            async with AsyncExitStack() as stack:
                if not http_api_enabled:
                    await stack.enter_async_context(_memory_lifespan(memory, initialize=initialize_memory, http=False))
                for server in (mcp_servers.multi_bank_app, mcp_servers.single_bank_app, mcp_servers.knowledge_bank_app):
                    await stack.enter_async_context(server.router.lifespan_context(server))
                await stack.enter_async_context(original_lifespan(app_instance))
                yield

        # Replace the app's lifespan with the chained version
        app.router.lifespan_context = chained_lifespan

        # Add MCP as a wrapping middleware — intercepts /mcp* requests directly,
        # passes everything else through to the FastAPI app. No Starlette Mount
        # means no 307 redirect for /mcp (no trailing slash).
        app.add_middleware(
            MCPMiddleware,
            memory=memory,
            prefix=mcp_mount_path,
            multi_bank_app=mcp_servers.multi_bank_app,
            single_bank_app=mcp_servers.single_bank_app,
            multi_bank_server=mcp_servers.multi_bank_server,
            single_bank_server=mcp_servers.single_bank_server,
            knowledge_bank_app=mcp_servers.knowledge_bank_app,
            knowledge_bank_server=mcp_servers.knowledge_bank_server,
        )

        logger.info(f"MCP server enabled at {mcp_mount_path}/")

    return app


# Re-export commonly used items for backwards compatibility
from .http import (
    CreateBankRequest,
    DispositionTraits,
    MemoryItem,
    RecallRequest,
    RecallResponse,
    RecallResult,
    ReflectRequest,
    ReflectResponse,
    RetainRequest,
)

__all__ = [
    "create_app",
    "RecallRequest",
    "RecallResult",
    "RecallResponse",
    "MemoryItem",
    "RetainRequest",
    "ReflectRequest",
    "ReflectResponse",
    "CreateBankRequest",
    "DispositionTraits",
]
