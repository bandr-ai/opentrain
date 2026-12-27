"""Which services the server attaches to each project, and which extra routes it serves.

Kept in one place so the order is explicit.
"""

from __future__ import annotations

from aiohttp import web

from opentrain.kernel.project import Project
from opentrain.server.app import Hub


def attach_all(hub: Hub) -> None:
    from opentrain.kernel.integrations import load_into_env, load_plugins

    load_into_env()
    load_plugins()
    hub.attachers.append(_engine)


def _engine(hub: Hub, p: Project) -> None:
    from opentrain.kernel.agent import Agents
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.loop import Runner
    from opentrain.kernel.questions import Questions
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import register_all

    p.services["agents"] = Agents(p)
    p.services["tools"] = Registry()
    register_all(p)
    from opentrain.kernel.permission import Permissions

    p.services["questions"] = Questions(p)
    from opentrain.kernel.proposals import Proposals

    p.services["proposals"] = Proposals(p)
    p.services["permissions"] = Permissions(p)
    p.services["runner"] = Runner(p, hub.loop)
    p.services["jobs"] = Jobs(p, hub.loop)
    from opentrain.app import telemetry

    p.store.subscribe(telemetry.Watcher(tools=list(p.services["tools"].tools)))  # OpenTrain's own tools, before MCP adds any
    from opentrain.app import artifacts

    # a page saved or decided reaches every open app as an event (artifact.saved / artifact.decided)
    artifacts.publish_to(p.state, lambda type, data: p.store.publish(type, data, durable=False))
    from opentrain.kernel.mcp_client import McpServers

    mcp = McpServers(p)
    p.services["mcp"] = mcp
    import threading

    threading.Thread(target=mcp.start, name=f"mcp {p.name}", daemon=True).start()


def extra_routes() -> list[web.RouteTableDef]:
    from opentrain.server.dashboard import routes as web_routes
    from opentrain.server.data_routes import routes as data_routes
    from opentrain.server.routes import routes
    from opentrain.server.sealed_routes import routes as sealed_routes
    from opentrain.server.sidebar import routes as sidebar_routes

    return [routes, data_routes, web_routes, sealed_routes, sidebar_routes]


def configure_app(app: web.Application) -> None:
    from opentrain.server.app import DEFAULT_AGENT

    app[DEFAULT_AGENT] = lambda p: p.services["agents"].default()
