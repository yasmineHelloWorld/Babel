"""FastAPI application: WebSocket /ws, health checks, metrics, and the UI."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import sysconfig
import threading
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import research, transfer_learning
from .config import Settings, get_settings
from .fashion_trainer import FashionTrainer
from .language_analysis import analyze_game_session, list_game_sessions
from .observability import (
    ERRORS,
    WS_CONNECTIONS_ACTIVE,
    WS_CONNECTIONS_TOTAL,
    bind_request_id,
    configure_logging,
    configure_tracing,
    get_request_id,
    http_observability_middleware,
    metrics_content_type,
    metrics_payload,
    record_training,
    record_ws_command,
    reset_request_id,
    shutdown_tracing,
    tracer_span,
)
from .rate_limit import SlidingWindowRateLimiter
from .trainer import BabelTrainer, TrainStats
from .validation import (
    CommandValidationError,
    EvolveCommand,
    JudgeAnswerCommand,
    JudgeStartCommand,
    ResetCommand,
    SkipCommand,
    WhisperCommand,
    parse_command,
)

log = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
DATA_FRONTEND_DIR = Path(sysconfig.get_path("data")) / "frontend"


def _frontend_file(filename: str) -> Path:
    candidate = FRONTEND_DIR / filename
    if candidate.is_file():
        return candidate
    return DATA_FRONTEND_DIR / filename


INTRO_FILE = _frontend_file("intro.html")
INDEX_FILE = _frontend_file("babel-whispering-dart.html")
settings: Settings = get_settings()

_ws_active = 0
_ws_slots = threading.Lock()
_tracer_provider = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _tracer_provider
    configure_logging(settings)
    _tracer_provider = configure_tracing(settings)
    log.info("Babel backend starting", extra={"component": "startup"})
    try:
        yield
    finally:
        shutdown_tracing(_tracer_provider)
        log.info("Babel backend stopped", extra={"component": "shutdown"})


app = FastAPI(
    title="Babel - emergent symbolic communication",
    version=settings.app_version,
    lifespan=lifespan,
)

cors_origins = settings.allowed_origins
if not cors_origins and settings.environment == "development":
    # Permit the repository's static preview to call the colocated API server.
    cors_origins = ("http://127.0.0.1:8766", "http://localhost:8766")
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-Request-ID", "Content-Type"],
    )


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request.app.state.settings = settings
    return await http_observability_middleware(request, call_next)


@app.get("/")
async def index() -> FileResponse:
    target = INTRO_FILE if INTRO_FILE.is_file() else INDEX_FILE
    return FileResponse(target)


@app.get("/game")
async def game() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/babel-whispering-dart.html")
async def game_page() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/finale.html")
async def finale_page() -> FileResponse:
    return FileResponse(_frontend_file("finale.html"))


@app.get("/research-lab.html")
async def research_lab_page() -> FileResponse:
    return FileResponse(_frontend_file("research-lab.html"))


@app.get("/api/research/training")
async def research_training_status() -> JSONResponse:
    return JSONResponse(research.public_job())


@app.get("/api/research/game-languages")
async def saved_game_languages() -> JSONResponse:
    return JSONResponse({"sessions": list_game_sessions(settings.log_dir)})


@app.get("/api/research/game-languages/{session_id}")
async def game_language_analysis(session_id: str) -> JSONResponse:
    try:
        return JSONResponse(analyze_game_session(settings.log_dir, session_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/research/transfers")
async def saved_language_transfers() -> JSONResponse:
    return JSONResponse({"runs": transfer_learning.list_transfers(settings.log_dir)})


@app.post("/api/research/transfers")
async def start_language_transfer(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        session_id = payload.get("session_id")
        seed = int(payload.get("seed", 17))
        replicates = int(payload.get("replicates", 3))
        if not isinstance(session_id, str):
            raise ValueError("session_id is required")
        return JSONResponse(
            transfer_learning.start_transfer(settings.log_dir, session_id, seed, replicates),
            status_code=202,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/research/transfers/{transfer_id}")
async def language_transfer_result(transfer_id: str) -> JSONResponse:
    try:
        return JSONResponse(transfer_learning.get_transfer(settings.log_dir, transfer_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/research/training")
async def start_research_training(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        options = {
            "training_samples": int(payload.get("training_samples", 10000)),
            "epochs": int(payload.get("epochs", 10)),
            "vocab_size": int(payload.get("vocab_size", 8)),
            "message_length": int(payload.get("message_length", 1)),
            "seed": int(payload.get("seed", 0)),
        }
        if options["training_samples"] not in {10000, 60000}:
            raise ValueError("Choose 10,000 or all 60,000 official training images")
        if not 1 <= options["epochs"] <= 200:
            raise ValueError("Epochs must be between 1 and 200")
        if options["vocab_size"] not in {2, 4, 8, 16}:
            raise ValueError("Choose a vocabulary size of 2, 4, 8, or 16")
        if options["message_length"] not in {1, 2, 3}:
            raise ValueError("Message length must be 1, 2, or 3 symbols")
        if not 0 <= options["seed"] <= 2**31 - 1:
            raise ValueError("Seed must be a nonnegative 32-bit integer")
        return JSONResponse(research.start_training(options), status_code=202)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/research/training")
async def stop_research_training() -> JSONResponse:
    return JSONResponse(research.stop_training())


@app.get("/api/research/examples/{index}")
async def research_test_example(index: int) -> JSONResponse:
    try:
        return JSONResponse(research.latest_test_example(index))
    except IndexError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/health/live")
async def live() -> JSONResponse:
    return JSONResponse({"status": "ok", "version": settings.app_version})


@app.get("/health/ready")
async def ready() -> JSONResponse:
    checks = {
        "frontend": INDEX_FILE.is_file(),
        "models": not settings.readiness_require_models
        or (_module_available("torch") and _module_available("numpy")),
        "logging": logging.getLogger().handlers != [],
    }
    status = "ok" if all(checks.values()) else "degraded"
    code = 200 if all(checks.values()) else 503
    return JSONResponse(
        {"status": status, "environment": settings.environment, "checks": checks},
        status_code=code,
    )


@app.get("/health/dependencies")
async def dependencies() -> JSONResponse:
    checks = {
        "torch": _module_available("torch"),
        "numpy": _module_available("numpy"),
        "prometheus_client": _module_available("prometheus_client"),
        "frontend": INDEX_FILE.is_file(),
    }
    status = "ok" if all(checks.values()) else "degraded"
    code = 200 if all(checks.values()) else 503
    return JSONResponse({"status": status, "checks": checks}, status_code=code)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(
        content=metrics_payload(),
        headers={"Content-Type": metrics_content_type()},
    )


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _stats_msg(stats: TrainStats) -> dict:
    payload = {
        "type": "stats",
        "epoch": stats.epoch,
        "listener_acc": stats.listener_acc,
        "rival_acc": stats.rival_acc,
        "consistency": stats.consistency,
        "entropy": stats.entropy,
        "topsim": stats.topsim,
        "lexicon": stats.lexicon,
    }
    if getattr(stats, "dataset", None) == "fashion_mnist":
        payload.update(
            {
                "dataset": stats.dataset,
                "pretrained_test_accuracy": stats.pretrained_test_accuracy,
                "pretrained_epochs": stats.pretrained_epochs,
                "message_length": stats.message_length,
                "vocab_size": stats.vocab_size,
                "training_rows": stats.training_rows,
                "validation_rows": stats.validation_rows,
                "session_id": stats.session_id,
            }
        )
    return payload


def _round_msg(round_data: dict) -> dict:
    return {"type": "round", **round_data}


def _error_msg(code: str, message: str) -> dict:
    return {
        "type": "error",
        "code": code,
        "message": message,
        "request_id": get_request_id(),
    }


def _acquire_slot() -> bool:
    global _ws_active
    with _ws_slots:
        if _ws_active >= settings.max_ws_connections:
            return False
        _ws_active += 1
        WS_CONNECTIONS_ACTIVE.set(_ws_active)
        return True


def _release_slot() -> None:
    global _ws_active
    with _ws_slots:
        _ws_active = max(0, _ws_active - 1)
        WS_CONNECTIONS_ACTIVE.set(_ws_active)


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    mode = websocket.query_params.get("mode", "classic")
    if mode not in {"classic", "fashion"}:
        await websocket.close(code=1008, reason="unsupported game mode")
        return
    origin = websocket.headers.get("origin")
    if settings.allowed_origins and origin not in settings.allowed_origins:
        WS_CONNECTIONS_TOTAL.labels(outcome="rejected").inc()
        await websocket.close(code=1008, reason="origin not allowed")
        return

    if not _acquire_slot():
        WS_CONNECTIONS_TOTAL.labels(outcome="rejected").inc()
        await websocket.accept()
        await websocket.send_json(_error_msg("capacity_exceeded", "too many active sessions"))
        await websocket.close(code=1013, reason="try again later")
        return

    WS_CONNECTIONS_TOTAL.labels(outcome="accepted").inc()
    loop = asyncio.get_running_loop()
    _, request_token = bind_request_id(websocket.headers.get("x-request-id"))
    trainer: BabelTrainer | FashionTrainer | None = None
    evolve_task: asyncio.Task | None = None
    limiter = SlidingWindowRateLimiter(
        settings.ws_rate_limit_messages, settings.ws_rate_limit_window_seconds
    )

    async def safe_send(payload: dict) -> None:
        try:
            await websocket.send_json(payload)
        except Exception as exc:
            log.debug(
                "WebSocket send failed",
                extra={"component": "ws", "error": type(exc).__name__},
            )

    async def run_blocking(func, *args):
        context = contextvars.copy_context()
        operation = functools.partial(func, *args)
        future = loop.run_in_executor(None, context.run, operation)
        return await asyncio.wait_for(future, timeout=settings.operation_timeout_seconds)

    async def stop_evolve() -> None:
        nonlocal evolve_task
        task = evolve_task
        evolve_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def evolve_loop() -> None:
        while True:
            started = time.perf_counter()
            try:
                stats = await run_blocking(trainer.train_step)
                elapsed = time.perf_counter() - started
                record_training(stats, elapsed)
                round_data = await run_blocking(trainer.sample_round)
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                ERRORS.labels(component="evolve", error="timeout").inc()
                await safe_send(_error_msg("operation_timeout", "training timed out"))
                return
            except Exception as exc:
                ERRORS.labels(component="evolve", error=type(exc).__name__).inc()
                log.exception("Evolve loop failed", extra={"component": "evolve"})
                await safe_send(_error_msg("internal_error", "training failed"))
                return
            await safe_send(_round_msg(round_data))
            await safe_send(_stats_msg(stats))
            await asyncio.sleep(0.08)

    async def dispatch(command) -> None:
        nonlocal evolve_task
        if isinstance(command, WhisperCommand):
            started = time.perf_counter()
            stats = await run_blocking(trainer.train_step)
            record_training(stats, time.perf_counter() - started)
            round_data = await run_blocking(trainer.sample_round)
            await safe_send(_round_msg(round_data))
            await safe_send(_stats_msg(stats))

        elif isinstance(command, EvolveCommand):
            if command.on:
                if evolve_task is None or evolve_task.done():
                    evolve_task = asyncio.create_task(evolve_loop())
            else:
                await stop_evolve()

        elif isinstance(command, SkipCommand):
            started = time.perf_counter()
            stats = await run_blocking(trainer.skip, command.n)
            record_training(stats, time.perf_counter() - started, steps=command.n)
            await safe_send(_stats_msg(stats))

        elif isinstance(command, JudgeStartCommand):
            await stop_evolve()
            first_round = await run_blocking(trainer.start_judge)
            await safe_send(first_round)

        elif isinstance(command, JudgeAnswerCommand):
            result = await run_blocking(trainer.answer_judge, command.index)
            await safe_send(result)
            if not result["finished"]:
                await asyncio.sleep(0.1)
                next_round = await run_blocking(trainer.judge_next_round)
                if next_round:
                    await safe_send(next_round)

        elif isinstance(command, ResetCommand):
            await stop_evolve()
            await run_blocking(trainer.reset, command.seed)
            stats = await run_blocking(trainer.current_stats)
            await safe_send(_stats_msg(stats))

    try:
        await websocket.accept()
        trainer_factory = FashionTrainer if mode == "fashion" else BabelTrainer
        trainer = await loop.run_in_executor(
            None,
            functools.partial(trainer_factory, seed=settings.seed, log_dir=settings.log_dir),
        )
        log.info(
            "WebSocket connected",
            extra={"component": "ws", "outcome": "accepted"},
        )
        await safe_send(_stats_msg(await run_blocking(trainer.current_stats)))

        while True:
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                break

            command_name = "<invalid>"
            started = time.perf_counter()
            try:
                allowed, retry_after = limiter.allow()
                if not allowed:
                    ERRORS.labels(component="ws", error="rate_limited").inc()
                    record_ws_command("<rate_limited>", "rejected", time.perf_counter() - started)
                    await safe_send(
                        {
                            "type": "error",
                            "code": "rate_limited",
                            "message": "too many commands",
                            "retry_after": round(retry_after, 3),
                        }
                    )
                    continue

                command = parse_command(
                    raw,
                    max_bytes=settings.max_ws_message_bytes,
                    max_skip_steps=settings.max_skip_steps,
                )
                command_name = command.cmd
                with tracer_span("ws.command", {"babel.command": command_name}):
                    await dispatch(command)
                record_ws_command(command_name, "ok", time.perf_counter() - started)

            except CommandValidationError as exc:
                ERRORS.labels(component="ws", error=exc.code).inc()
                record_ws_command(command_name, "rejected", time.perf_counter() - started)
                await safe_send(_error_msg(exc.code, str(exc)))
            except asyncio.TimeoutError:
                ERRORS.labels(component="ws", error="timeout").inc()
                record_ws_command(command_name, "timeout", time.perf_counter() - started)
                await safe_send(_error_msg("operation_timeout", "operation timed out"))
            except Exception as exc:
                ERRORS.labels(component="ws", error=type(exc).__name__).inc()
                record_ws_command(command_name, "error", time.perf_counter() - started)
                log.exception(
                    "WebSocket command failed",
                    extra={"component": "ws", "command": command_name},
                )
                await safe_send(_error_msg("internal_error", "command failed"))

    except WebSocketDisconnect:
        log.info("WebSocket disconnected", extra={"component": "ws", "outcome": "closed"})
    except Exception:
        log.exception("WebSocket endpoint failed", extra={"component": "ws"})
    finally:
        await stop_evolve()
        if trainer is not None:
            try:
                await loop.run_in_executor(None, trainer.close)
            except Exception:
                log.exception("Failed to close trainer", extra={"component": "ws"})
        _release_slot()
        reset_request_id(request_token)
