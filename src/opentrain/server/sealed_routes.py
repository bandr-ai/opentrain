"""Sealed items in full, for the person's own browser only.

A sealed task, a held-out row or work a sealed task came from is what a model is scored on, so the agent and
training never see it. The person may: these routes answer only a browser signed in by a link their own
terminal made (``person_only`` in ``server/app.py``), and refuse the server password, the agent's tools and any
other cookie with 403. Nothing they return is logged, published as an event or written anywhere.
The held-out rows of a dataset are served the same way by ``/api/board/grid?reveal=1``.
"""

from __future__ import annotations

import asyncio

from aiohttp import web

from opentrain.server.app import ApiError, is_person, ok, person_only, project_of

routes = web.RouteTableDef()


@routes.get("/api/sealed")
async def access(request: web.Request):
    """Whether this browser may open sealed items."""
    return ok({"person": is_person(request)})


@routes.get("/api/sealed/tasks/{tid}")
async def sealed_task(request: web.Request):
    from opentrain.web import api, sealed

    person_only(request)
    try:
        return ok(await asyncio.to_thread(sealed.task, project_of(request).state, request.match_info["tid"]))
    except api.NotFound:
        raise ApiError(404, "no sealed task by that id", "not_found") from None


@routes.get("/api/sealed/traces/{key}")
async def sealed_trace(request: web.Request):
    from opentrain.app import views

    person_only(request)
    try:
        return ok(await asyncio.to_thread(views.trace_example, project_of(request), request.match_info["key"],
                                          sealed_ok=True))
    except KeyError:
        raise ApiError(404, "no trace example by that key", "not_found") from None
