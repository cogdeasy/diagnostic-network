"""FastAPI application behind the Diagnostic Network review console.

The console is a thin layer over the library: it edits a spec, runs it, and shows the same stages
the CLI does. Nothing about a diagnosis is decided here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..spec import SpecError, load_specs
from .service import Runner, UnknownEngineError, spec_from_yaml, spec_summary

STATIC_DIR = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    yaml: str
    seed: int = 7


class EngineRequest(RunRequest):
    engine_id: str


def create_app(spec_dir: str | Path = "specs") -> FastAPI:
    spec_dir = Path(spec_dir)
    app = FastAPI(title="Diagnostic Network console")
    runner = Runner()

    def _parse(text: str):
        """An unfinished spec in the editor is a 400, not a server error."""
        try:
            return spec_from_yaml(text)
        except (SpecError, yaml.YAMLError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _call(work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """A spec naming an analytic or feature that does not exist is also a 400.

        Those names are only resolvable once the pipeline runs, so they surface as ``KeyError``
        from the registry or the symptom stage rather than at parse time.
        """
        try:
            return work()
        except UnknownEngineError as exc:
            raise HTTPException(status_code=404, detail=f"unknown engine {exc}") from exc
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=f"spec refers to unknown {exc}") from exc

    @app.get("/api/specs")
    def list_specs() -> list[dict[str, Any]]:
        return [
            {**spec_summary(spec), "path": str(spec.source), "yaml": Path(spec.source).read_text()}
            for spec in load_specs(spec_dir)
        ]

    @app.post("/api/run")
    def run(request: RunRequest) -> dict[str, Any]:
        spec = _parse(request.yaml)
        return _call(lambda: runner.run(spec, request.seed))

    @app.post("/api/distributions")
    def distributions(request: RunRequest) -> dict[str, Any]:
        spec = _parse(request.yaml)
        return _call(lambda: runner.distributions(spec, request.seed))

    @app.post("/api/engine")
    def engine(request: EngineRequest) -> dict[str, Any]:
        spec = _parse(request.yaml)
        return _call(lambda: runner.engine_detail(spec, request.seed, request.engine_id))

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
