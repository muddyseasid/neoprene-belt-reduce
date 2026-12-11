"""Handler-registry HTTP API server using Python standard library ThreadingHTTPServer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Mapping
from urllib.parse import parse_qs, urlsplit

from neoprene_belt_reduce.belt_snapshot_db import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    ShardRevocationError,
    SnapshotNotFoundError,
)
from neoprene_belt_reduce.calender_replay_kit import CalenderReplayKitService
from neoprene_belt_reduce.pipeline import CalenderPipeline

RouteHandler = Callable[[Mapping[str, object]], tuple[int, dict[str, object]]]


@dataclass(frozen=True)
class RegisteredRoute:
    """Declarative route registration entry."""

    method: str
    path: str
    description: str
    handler: RouteHandler


class CalenderHttpRouter:
    """Socket-free handler-registry router dispatching HTTP routes to pipeline services."""

    def __init__(
        self, pipeline: CalenderPipeline, replay_kit: CalenderReplayKitService | None = None
    ) -> None:
        self._pipeline = pipeline
        self._replay_kit = replay_kit or CalenderReplayKitService()
        self._routes: dict[tuple[str, str], RegisteredRoute] = {}
        self.register("GET", "/healthz", "Service liveness and ledger version probe", self._handle_healthz)
        self.register("GET", "/routes", "List registered API routes", self._handle_routes)
        self.register("POST", "/api/v1/calender/submit", "Ingest and commit a calendering micro-batch", self._handle_submit)
        self.register("GET", "/api/v1/calender/ledger", "Inspect active snapshot version, weights, and audit log", self._handle_ledger)
        self.register("GET", "/api/v1/calender/rolls", "List per-roll peel-strength receipts with shard evidence", self._handle_rolls)
        self.register("GET", "/api/v1/calender/roll-receipts", "Alias for /api/v1/calender/rolls", self._handle_rolls)
        self.register("POST", "/api/v1/calender/rollback", "Atomically roll back active version and purge pending gradients", self._handle_rollback)
        self.register("POST", "/api/v1/calender/replay", "Execute six-mode parity audit or fault-injection replay suite", self._handle_replay)
        self.register("POST", "/api/v1/calender/roll-replay", "Run roll shard recovery, isolation, and coalescing audit", self._handle_roll_replay)

    def register(self, method: str, path: str, description: str, handler: RouteHandler) -> None:
        key = (method.upper(), path)
        self._routes[key] = RegisteredRoute(key[0], path, description, handler)

    def _handle_healthz(self, _: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        state = self._pipeline.get_ledger_state()
        return (
            HTTPStatus.OK,
            {
                "status": "ok",
                "service": "neoprene_belt_reduce",
                "active_version_id": state["active_version_id"],
                "active_generation": state["active_generation"],
            },
        )

    def _handle_routes(self, _: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        listed = [
            {"method": r.method, "path": r.path, "description": r.description}
            for _, r in sorted(self._routes.items())
        ]
        return (HTTPStatus.OK, {"routes": listed})

    @staticmethod
    def _optional_int(body: Mapping[str, object], *keys: str) -> int | None:
        for key in keys:
            if key in body and body[key] is not None:
                return int(body[key])  # type: ignore[arg-type]
        return None

    def _handle_submit(self, body: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        submission_key = str(body.get("submission_key", "")).strip()
        if not submission_key:
            raise ValueError("submission_key is required")
        readings = body.get("readings")
        if not isinstance(readings, list) or not readings:
            raise ValueError("readings must be a non-empty list")
        cutoff_raw, exp_raw, shard_raw = body.get("cutoff_ts_ms"), body.get("expected_generation"), body.get("shard_id")
        empty_slots = body.get("empty_slots", body.get("slots"))
        if empty_slots is not None and not isinstance(empty_slots, list):
            raise ValueError("empty_slots must be a list")
        expected_shards = body.get("roll_expected_shards", body.get("expected_shards"))
        if expected_shards is not None and not isinstance(expected_shards, Mapping):
            raise ValueError("roll_expected_shards must be an object mapping roll_key to shard count")
        result = self._pipeline.submit_batch(
            submission_key=submission_key,
            readings=readings,
            cutoff_ts_ms=None if cutoff_raw is None else int(cutoff_raw),
            shard_id=None if shard_raw is None else str(shard_raw),
            expected_generation=None if exp_raw is None else int(exp_raw),
            commit_optimizer=bool(body.get("commit_optimizer", True)),
            now_ts_ms=self._optional_int(
                body, "now_ts_ms", "now_ms", "submitted_at_ms", "eval_ts_ms"
            ),
            max_reading_age_ms=self._optional_int(
                body, "max_reading_age_ms", "reading_ttl_ms", "max_age_ms", "ttl_ms"
            ),
            empty_slots=empty_slots,  # type: ignore[arg-type]
            roll_expected_shards=expected_shards,  # type: ignore[arg-type]
        )
        return (HTTPStatus.OK, result)

    def _handle_ledger(self, _: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        return (HTTPStatus.OK, self._pipeline.get_ledger_state())

    def _handle_rolls(self, query: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        line = query.get("roller_line")
        lot = query.get("belt_lot")
        receipts = self._pipeline.get_roll_receipts(
            roller_line=None if line is None else str(line),
            belt_lot=None if lot is None else str(lot),
        )
        return (HTTPStatus.OK, {"rolls": receipts, "roll_count": len(receipts)})

    def _handle_rollback(self, body: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        if "target_version_id" not in body:
            raise ValueError("target_version_id is required")
        exp_raw = body.get("expected_generation")
        receipt = self._pipeline.rollback_version(
            target_version_id=int(body["target_version_id"]),
            expected_generation=None if exp_raw is None else int(exp_raw),
        )
        return (HTTPStatus.OK, receipt)

    def _handle_replay(self, body: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        mode = str(body.get("mode", "parity")).lower()
        seed = int(body.get("seed", 42))
        if mode == "parity":
            return (
                HTTPStatus.OK,
                self._replay_kit.run_six_mode_parity(
                    micro_batch_size=int(body.get("micro_batch_size", 3)), seed=seed
                ).to_dict(),
            )
        if mode == "fault":
            return (HTTPStatus.OK, self._replay_kit.run_fault_replay(seed=seed).to_dict())
        if mode == "roll":
            return self._handle_roll_replay(body)
        raise ValueError(f"Unsupported replay mode: {mode}")

    def _handle_roll_replay(self, body: Mapping[str, object]) -> tuple[int, dict[str, object]]:
        seed = int(body.get("seed", 42))
        return (HTTPStatus.OK, self._replay_kit.run_roll_shard_replay(seed=seed).to_dict())

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, object]]:
        """Dispatch an HTTP request directly and map domain exceptions to status codes."""
        parsed_url = urlsplit(raw_path)
        clean_path = parsed_url.path
        route = self._routes.get((method.upper(), clean_path))
        if route is None:
            return (HTTPStatus.NOT_FOUND, {"error": "not_found", "message": f"No route for {method.upper()} {clean_path}"})
        payload: dict[str, object] = {}
        query = parse_qs(parsed_url.query, keep_blank_values=True)
        for key, values in query.items():
            if values:
                payload[key] = values[-1]
        if body_bytes:
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return (HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "message": str(exc)})
            if not isinstance(decoded, dict):
                return (HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "message": "JSON body must be an object"})
            payload.update(decoded)
        try:
            return route.handler(payload)
        except (ConcurrencyConflictError, IdempotencyConflictError) as exc:
            return (HTTPStatus.CONFLICT, {"error": type(exc).__name__, "message": str(exc)})
        except SnapshotNotFoundError as exc:
            return (HTTPStatus.NOT_FOUND, {"error": type(exc).__name__, "message": str(exc)})
        except (ValueError, ShardRevocationError) as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "message": str(exc)})


def create_http_server(host: str, port: int, router: CalenderHttpRouter) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given handler-registry router."""

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: Mapping[str, object]) -> None:
            raw = json.dumps(data, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._send_json(*router.dispatch("GET", self.path))

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            self._send_json(*router.dispatch("POST", self.path, raw_body))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), _Handler)
