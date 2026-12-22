"""Real local MLflow Model Registry + native pinned Core, all synthetic."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import mlflow
import pytest
import sklearn
from aigov_py.trusted import (
    AgentActor,
    ApproverActor,
    CoreClient,
    Decision,
    build_policy_document,
    migrate,
    provision,
)
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression

from reference import ALIAS, MODEL, SPEC, TOOLS, ReleaseControl, proposal

CORE_PIN = "296fc39571f77113e5ef5fee9c41a51b729d9056"


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def command(*args):
    subprocess.run(
        args,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
    )


@pytest.fixture(scope="module")
def local_core(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow-core")
    binary = Path(os.environ["AIGOV_TEST_CORE_BINARY"]).resolve(strict=True)
    pg = Path(os.environ["AIGOV_TEST_PG_BIN"]).resolve(strict=True)
    pg_port, core_port = port(), port()
    data = root / "pg"
    command(
        str(pg / "initdb"),
        "-D",
        str(data),
        "-A",
        "trust",
        "-U",
        "postgres",
        "--no-locale",
        "-E",
        "UTF8",
    )
    command(
        str(pg / "pg_ctl"),
        "-D",
        str(data),
        "-l",
        str(root / "postgres.log"),
        "-o",
        f"-h 127.0.0.1 -p {pg_port} -c unix_socket_directories=''",
        "-w",
        "start",
    )
    proc = None
    try:
        now = datetime.now(UTC)
        created, expires = (
            (now - timedelta(minutes=5)).isoformat(),
            (now + timedelta(days=1)).isoformat(),
        )
        identity = "operator@synthetic.example"
        policy = build_policy_document(
            policy_id="mlflow-synthetic",
            issuer_id="mlflow-fixture",
            issuer_display_name="Synthetic fixture",
            created_at_utc=created,
            read_tools=[],
            write_tools=[SPEC.name],
            approvers=[identity],
            approval_max_age_seconds=300,
        )
        built = provision(
            root,
            tenant="mlflow-synthetic",
            approvers={"operator": identity},
            agent_identity="agent:mlflow",
            executor_identity="executor:mlflow",
            policy_document=policy,
            policy_issuer_id="mlflow-fixture",
            policy_signer="fixture-only",
            policy_created_at_utc=created,
            policy_expires_at_utc=expires,
            auth_ttl_seconds=120,
        )
        ledger = root / "ledger"
        ledger.mkdir()
        url = f"http://127.0.0.1:{core_port}"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "RUST_LOG": "warn",
            **built["env"],
            "AIGOV_BIND": f"127.0.0.1:{core_port}",
            "AIGOV_DATABASE_URL": f"postgresql://postgres@127.0.0.1:{pg_port}/postgres",
            "AIGOV_LEDGER_DIR": str(ledger),
        }
        with (root / "core.log").open("w") as stream:
            proc = subprocess.Popen(
                [str(binary)],
                cwd=root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        for _ in range(120):
            if proc.poll() is not None:
                pytest.fail("native Core startup failed")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    health = json.load(response)
                break
            except OSError:
                time.sleep(0.25)
        else:
            pytest.fail("Core health timeout")
        assert health["build_revision"] == CORE_PIN
        yield url, built["state"], identity
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        command(str(pg / "pg_ctl"), "-D", str(data), "-m", "fast", "-w", "stop")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-models")
    for number, slope in enumerate([2, 3, 4], start=1):
        fitted = LinearRegression().fit([[0], [1], [2]], [0, slope, 2 * slope])
        mlflow.sklearn.save_model(
            fitted,
            path=str(root / f"version_{number}"),
            pip_requirements=[
                f"scikit-learn=={sklearn.__version__}",
                f"mlflow=={mlflow.__version__}",
            ],
            serialization_format="skops",
        )
    return root


def make_fixture(local_core, tmp_path, models, scenario):
    assert mlflow.__version__ == "3.19.0"
    url, state, identity = local_core
    target = tmp_path / "artifacts"
    shutil.copytree(models, target)
    registry = f"sqlite:///{tmp_path / 'registry.sqlite'}"
    client = MlflowClient(tracking_uri=registry, registry_uri=registry)
    client.create_registered_model(MODEL)
    for n in (1, 2, 3):
        v = client.create_model_version(MODEL, (target / f"version_{n}").as_uri())
        assert str(v.version) == str(n) and v.status == "READY"
    client.set_registered_model_alias(MODEL, ALIAS, "1")
    expected = proposal(client, target, "2")
    assert (
        len({proposal(client, target, str(n))["artifact_sha256"] for n in (1, 2, 3)})
        == 3
    )
    store = tmp_path / "executor.sqlite"
    migrate(store, backup_dir=None)
    run, call = "mlflow-run-" + uuid4().hex, "mlflow-call-" + uuid4().hex
    agent = AgentActor(CoreClient(url, state["keys"]["agent"]), run, TOOLS)
    approver = ApproverActor(
        CoreClient(url, state["keys"]["operator"]), identity, TOOLS
    )
    request = agent.request_approval(SPEC.name, expected, call)
    assert request.decision == Decision.ALLOW and request.event_id
    approved = approver.decide(
        run_id=run,
        request=request,
        tool=SPEC.name,
        args=expected,
        tool_call_id=call,
        approve=True,
    )
    assert approved.decision == Decision.ALLOW and approved.event_id
    wrapper = ReleaseControl(
        core_url=f"http://127.0.0.1:{port()}" if scenario == "unavailable" else url,
        run_id=run,
        call_id=call,
        approval_event_id=None if scenario == "no_approval" else approved.event_id,
        agent_key=state["keys"]["agent"],
        executor_key=state["keys"]["executor"],
        public_key=state["authorization_public_key"],
        audience=state["executor_audience"],
        registry_uri=registry,
        artifact_root=target,
        execution_store=store,
    )
    return wrapper, agent, run, expected


def readback(wrapper):
    # Separate actual MLflow client, no inference from the operation response.
    client = MlflowClient(
        tracking_uri=wrapper.registry_uri, registry_uri=wrapper.registry_uri
    )
    return str(client.get_model_version_by_alias(MODEL, ALIAS).version)


@pytest.mark.parametrize(
    "scenario,expected_status",
    [
        ("approved", "ALLOW_NOT_EXECUTED"),
        ("changed_version", "DENIED_BY_CORE"),
        ("changed_digest", "DENIED_BY_CORE"),
        ("missing_version", "DENIED_BY_CORE"),
        ("no_approval", "NO_APPROVAL"),
        ("unavailable", "UNKNOWN_AUTHORIZATION"),
        ("invalid_alias", "INVALID_ARGS"),
        ("allowed_no_redeem", "ALLOW_NOT_EXECUTED"),
        ("changed_after_allow", "ALLOW_NOT_EXECUTED"),
        ("artifact_changed", "ALLOW_NOT_EXECUTED"),
    ],
)
def test_actual_model_registry(local_core, tmp_path, models, scenario, expected_status):
    wrapper, agent, run, expected = make_fixture(local_core, tmp_path, models, scenario)
    args = expected.copy()
    if scenario == "changed_version":
        args = proposal(wrapper.client(), wrapper.artifact_root, "3")
    if scenario == "missing_version":
        args["version"] = "999"
    if scenario == "changed_digest":
        args["artifact_sha256"] = "a" * 64
    if scenario == "invalid_alias":
        args["alias"] = "other"
    decision = wrapper.authorize(args)
    assert decision.status == expected_status
    assert readback(wrapper) == "1"  # every pre-effect outcome leaves state unchanged
    outcome = None
    if expected_status == "ALLOW_NOT_EXECUTED":
        assert decision.signed is not None
        if scenario == "changed_after_allow":
            args = proposal(wrapper.client(), wrapper.artifact_root, "3")
        if scenario == "artifact_changed":
            # Modify an inert metadata file in this test's disposable copy only.
            (wrapper.artifact_root / "version_2" / "requirements.txt").write_text(
                "synthetic changed metadata\n"
            )
        if scenario != "allowed_no_redeem":
            outcome = wrapper.redeem(args, decision.signed)
    else:
        assert decision.signed is None
    if scenario == "approved":
        assert outcome.executed and outcome.receipt_recorded
        assert readback(wrapper) == "2"
        assert proposal(wrapper.client(), wrapper.artifact_root, "2") == expected
    else:
        assert readback(wrapper) == "1"
        if outcome is not None:
            assert not outcome.executed
            if scenario == "artifact_changed":
                assert outcome.reason == "blocked:artifact_identity_mismatch"
                assert outcome.receipt_recorded
            else:
                assert not outcome.receipt_recorded
    verified, _ = agent.core.verify_run(run)
    assert verified
    print(
        f"{scenario}: {decision.status}; executor={outcome.reason if outcome else 'not called'}; alias=1->{readback(wrapper)}; receipt={outcome.receipt_recorded if outcome else False}"
    )
