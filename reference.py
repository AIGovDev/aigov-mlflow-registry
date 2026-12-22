"""Synthetic local MLflow model alias authorization with real Core execution.

This wrapper is not a registry-wide enforcement mechanism: direct MLflow client
access remains out of scope. An alias is a registry pointer, not a deployment.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from aigov_py.trusted import (
    AgentActor,
    CoreClient,
    Decision,
    ExecutionStore,
    Executor,
    ToolSpec,
)
from mlflow.tracking import MlflowClient

SPEC = ToolSpec(
    "mlflow_set_fixture_alias",
    action="registry:alias",
    kind="write",
    resource_key="model_name",
)
TOOLS = {SPEC.name: SPEC}
MODEL = "aigov-synthetic-linear"
ALIAS = "champion"
FIELDS = {"model_name", "alias", "version", "artifact_source", "artifact_sha256"}


def manifest_digest(root: Path) -> str:
    """Digest the exact path/content set of a small local synthetic artifact."""
    if not root.is_dir() or root.is_symlink():
        raise ValueError("existing artifact directory required")
    records = []
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink not permitted")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("regular files only")
        size = path.stat().st_size
        if len(records) >= 64 or total + size > 2_000_000:
            raise ValueError("fixture artifact bounds exceeded")
        data = path.read_bytes()
        total += len(data)
        if total > 2_000_000:
            raise ValueError("fixture artifact bounds exceeded")
        records.append(
            [path.relative_to(root).as_posix(), hashlib.sha256(data).hexdigest()]
        )
    if not records or not (root / "MLmodel").is_file():
        raise ValueError("MLflow model metadata required")
    return hashlib.sha256(
        json.dumps(records, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def artifact_root_for(
    client: MlflowClient, root: Path, name: str, version: str
) -> Path:
    """Resolve registry-reported model source to a strictly local fixture directory."""
    version_record = client.get_model_version(name, version)
    if (
        version_record.status != "READY"
        or str(version_record.version) != version
        or version_record.name != name
    ):
        raise ValueError("unexpected model version")
    parsed = urlsplit(version_record.source)
    if parsed.scheme != "file" or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("only local file URI permitted")
    candidate = Path(unquote(parsed.path))
    if candidate.is_symlink():
        raise ValueError("symlink directory not permitted")
    local = candidate.resolve(strict=True)
    root = root.resolve(strict=True)
    if local.parent != root or candidate != local:
        raise ValueError("artifact not an immediate child of fixture directory")
    return local


def proposal(client: MlflowClient, root: Path, version: str) -> dict[str, str]:
    """Build the exact arguments that a separate simulated operator approves."""
    source = artifact_root_for(client, root, MODEL, version)
    return {
        "model_name": MODEL,
        "alias": ALIAS,
        "version": version,
        "artifact_source": source.name,
        "artifact_sha256": manifest_digest(source),
    }


def valid_args(args: Any) -> bool:
    return (
        isinstance(args, dict)
        and set(args) == FIELDS
        and all(isinstance(v, str) for v in args.values())
        and args["model_name"] == MODEL
        and args["alias"] == ALIAS
        and re.fullmatch(r"[1-9][0-9]{0,5}", args["version"]) is not None
        and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args["artifact_source"]) is not None
        and re.fullmatch(r"[0-9a-f]{64}", args["artifact_sha256"]) is not None
    )


@dataclass(frozen=True)
class ApprovalDecision:
    """Narrow authorization-stage outcome with a private signed grant when allowed."""

    status: str
    signed: dict[str, Any] | None = None


@dataclass(frozen=True)
class ReleaseControl:
    """Fixture-owned configuration, never supplied by model arguments."""

    core_url: str
    run_id: str
    call_id: str
    approval_event_id: str | None
    agent_key: str
    executor_key: str
    public_key: str
    audience: str
    registry_uri: str
    artifact_root: Path
    execution_store: Path

    def __post_init__(self) -> None:
        u = urlsplit(self.core_url)
        if (
            u.scheme != "http"
            or u.hostname != "127.0.0.1"
            or u.port is None
            or u.username
            or u.password
            or u.path not in ("", "/")
            or u.query
            or u.fragment
        ):
            raise ValueError("explicit loopback Core URL required")
        if (
            not self.registry_uri.startswith("sqlite:////")
            or not Path(self.registry_uri[len("sqlite:///") :]).is_file()
            or "?" in self.registry_uri
            or "#" in self.registry_uri
        ):
            raise ValueError("existing local SQLite registry required")
        if self.agent_key == self.executor_key:
            raise ValueError("separate actor keys required")

    def client(self) -> MlflowClient:
        return MlflowClient(
            tracking_uri=self.registry_uri, registry_uri=self.registry_uri
        )

    def authorize(self, args: dict[str, Any]) -> ApprovalDecision:
        """Pre-effect authorization; ALLOW is not evidence that an alias moved."""
        if not valid_args(args):
            return ApprovalDecision("INVALID_ARGS")
        if not self.approval_event_id:
            return ApprovalDecision("NO_APPROVAL")
        try:
            actor = AgentActor(
                CoreClient(self.core_url, self.agent_key, timeout_sec=2),
                self.run_id,
                TOOLS,
            )
            result = actor.submit_write(
                SPEC.name, args, self.call_id, self.approval_event_id
            )
            if result.decision == Decision.INDETERMINATE:
                return ApprovalDecision("UNKNOWN_AUTHORIZATION")
            if result.decision != Decision.ALLOW:
                return ApprovalDecision("DENIED_BY_CORE")
            if not isinstance(result.authorization, dict):
                return ApprovalDecision("UNKNOWN_AUTHORIZATION")
            return ApprovalDecision("ALLOW_NOT_EXECUTED", result.authorization)
        except Exception:  # noqa: BLE001 - unexpected authorization failure must fail closed
            return ApprovalDecision("UNKNOWN_AUTHORIZATION")

    def redeem(self, args: dict[str, Any], signed: dict[str, Any]):
        """Verify/redeem final signed arguments then attempt the real MLflow alias change."""

        def perform(
            tool: str, verified: dict[str, Any], execution_id: str
        ) -> dict[str, Any]:
            if tool != SPEC.name or not valid_args(verified):
                return {"success": False, "blocked_reason": "outside_fixture"}
            client = self.client()
            try:
                current = proposal(client, self.artifact_root, verified["version"])
                if current != verified:
                    return {
                        "success": False,
                        "blocked_reason": "artifact_identity_mismatch",
                    }
            except (OSError, ValueError):
                return {
                    "success": False,
                    "blocked_reason": "artifact_identity_unavailable",
                }
            # This is the consequential local operation; not a serving deployment.
            # The digest check precedes it but is not atomic with the MLflow DB write.
            client.set_registered_model_alias(MODEL, ALIAS, verified["version"])
            return {
                "success": True,
                "data": {
                    "model_name": MODEL,
                    "alias": ALIAS,
                    "version": verified["version"],
                },
            }

        executor = Executor(
            core=CoreClient(self.core_url, self.executor_key, timeout_sec=2),
            public_key_b64=self.public_key,
            audience=self.audience,
            store=ExecutionStore(self.execution_store),
            tools=TOOLS,
            performer=perform,
        )
        return executor.execute(
            run_id=self.run_id, tool=SPEC.name, arguments=args, signed=signed
        )
