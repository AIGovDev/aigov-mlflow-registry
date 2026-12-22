# AIGov × MLflow — local Model Registry alias authorization reference

This is a standalone synthetic local integration reference, not an accepted upstream MLflow feature, endorsement, production release controller, deployed model or registry-wide security guarantee.

## What the reference does

The test uses the real open-source MLflow Model Registry with a fresh SQLite backing database and three tiny synthetic scikit-learn `LinearRegression` models saved as real MLflow sklearn artifacts using `skops`. They are trained on three generated points with different slopes; they are not user or customer models. No model is deployed or loaded for serving. Each case registers versions 1, 2 and 3 of a single synthetic model, checks that their artifact manifests differ, and initializes the MLflow alias `champion` to version 1. The separately simulated operator approves the exact proposal to point the alias at version 2. Version 3 is an existing but unapproved alternative, and version 999 is absent.

The bound proposal contains the registered model name, alias, version number, source directory identifier, and SHA-256 digest of the local model artifact's path/content manifest. The registry source is resolved to the immediately contained, existing local artifact directory configured by the harness. Symlink entries and out-of-scope paths are refused. A digest is recomputed from all small regular files at that location, sorted by path, using SHA-256 file hashes and a deterministic JSON encoding. The approval is based on those exact bytes and arguments, not an untrusted version description. This is a point-in-time measurement of mutable files, not a proof of immutable storage.

A real Core request and separately simulated approver generate the approval independently of the proposed invocation. `ReleaseControl.authorize` calls native AIGov Core and returns `ALLOW_NOT_EXECUTED` only with a real signed grant; changed or missing approval, unknown Core, and malformed fixture requests do not proceed. `ReleaseControl.redeem` invokes the actual AIGov SDK Executor, which validates the proposed final arguments, checks live authorization via Core and handles signed grant redemption. The performer independently re-resolves the registry version and checks its current artifact manifest before invoking `MlflowClient.set_registered_model_alias`. The test reads the resulting alias using a separately instantiated `MlflowClient.get_model_version_by_alias`, rather than treating a gate verdict or receipt as state evidence.

## Tested observations

All ten actual local integration tests passed. The approved and redeemed call changed `champion` from version 1 to 2 with a success receipt. The other nine cases left the alias at version 1. In particular:

| Scenario | Authorization | Executor result | Registry alias |
|---|---|---|---|
| Approved exact candidate | Allow, not executed | Executed, receipt | 1 → 2 |
| Changed target to real version 3 | Denied by Core | Not called | 1 → 1 |
| Changed artifact digest | Denied by Core | Not called | 1 → 1 |
| Nonexistent version 999 | Denied by Core | Not called | 1 → 1 |
| Missing approval | No approval | Not called | 1 → 1 |
| Unreachable Core | Unknown authorization | Not called | 1 → 1 |
| Different alias | Invalid arguments | Not called | 1 → 1 |
| Allow without redemption | Allow, not executed | Not called | 1 → 1 |
| Changed target to real version 3 after Allow | Allow, not executed | Authorization argument mismatch, no receipt | 1 → 1 |
| Local artifact bytes changed after Allow | Allow, not executed | Blocked: artifact identity mismatch, blocked receipt | 1 → 1 |

A blocked receipt is evidence of a recorded blocked outcome, not a committed alias change. Every pre-redemption readback returned version 1; only the approved and redeemed case changed it. All ten Core ledgers were verified. No adaptive model or attack benchmark is involved.

## Reproduction

Tested pins:
- [MLflow 3.19.0](https://github.com/mlflow/mlflow/tree/07ebabf4878426771cb360ca7febdf2b6ad497a3), official package release. Apache-2.0.
- [AIGov Core](https://github.com/AIGovDev/aigov-core/tree/296fc39571f77113e5ef5fee9c41a51b729d9056), native revision `296fc39571f77113e5ef5fee9c41a51b729d9056`, SDK `0.4.0rc1`; AGPL-3.0 at this revision. Native build Rust 1.100.1, `cargo build --locked --bin aigov_audit` in `rust/`.
- CPython 3.12.2, PostgreSQL 18.7 (local Core database), scikit-learn 1.10.0, skops 0.16.0, SQLite (local MLflow registry and executor stores). Exact distribution snapshot in `requirements-tested.txt`.

Use a disposable local environment and a non-root PostgreSQL server toolchain. Clone the pinned Core source separately, install the pinned packages and build the native binary:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-tested.txt
.venv/bin/python -m pip install --no-deps -e /path/to/aigov-core/python
(cd /path/to/aigov-core/rust && cargo build --locked --bin aigov_audit)
MLFLOW_ENABLE_TELEMETRY=false DO_NOT_TRACK=1 \
AIGOV_TEST_CORE_BINARY=/path/to/aigov-core/rust/target/debug/aigov_audit \
AIGOV_TEST_PG_BIN=/path/to/postgresql/bin \
.venv/bin/python -m pytest -xq -s
```

Run without cloud/model credentials. Test runtime uses local SQL databases, local file artifacts, dedicated loopback Core and PostgreSQL, and no tracking server, serving deployment or cloud registry. Logs and pytest temporary paths can retain disposable generated keys, SQLite databases and synthetic model files; do not share them. No model weights, raw data, private configs, DBs, credentials or dependency code are included in this repository. The newly authored code is licensed AGPL-3.0-only. The implementation and local verification were AI-assisted on behalf of the AIGov maintainer; results are not independent.

Final run: `10 passed in 11.79s`. Ruff lint and format checks on the two new Python files passed. The MLflow helper reported that the sandbox environment lacked an installed pip version for recording in its generated conda.yaml; this is a fixture packaging warning and did not block model saving, actual model-version registration, or alias verification. A fresh pip-based environment can record its version normally.

## Scope and limitations

An MLflow version ID is a registry version reference, and its alias is a mutable registry pointer. A source could remain mutable despite the version ID; the artifact check observes local bytes at a point in time. No serving deployment, load, traffic switch, storage immutability, atomic digest-plus-alias compare-and-set, concurrency guarantee, crash recovery, production RBAC policy, cryptographic proof of a running model, or general prevention rate is asserted. External use must check registry authorization, source identity, protected execution path, state freshness and post-operation verification for its own environment. The direct registry API is not intercepted by this wrapper: callers with separate registry write permissions can change aliases directly. The fixture uses only the explicit governed entry point and does not claim coverage of the entire registry. The registry source and file digest check are not atomic with the MLflow database mutation. A performer exception after beginning execution would require independent state reconciliation, not an assumption of no write.

The existing AIGov Core issues #19/#27/#23 concern attaching evidence exports to MLflow experiment/evaluation artifacts. This reference is distinct: one local alias action authorized and independently read back. No export workflow or Core change is included.

## Contribution status

This external reference uses documented MLflow calls, not internal APIs. It is not an upstream MLflow plugin or a contribution accepted by the project. Existing dependency licenses are unchanged. No upstream submission or code transfer is proposed. See MLflow's [Contributing](https://github.com/mlflow/mlflow/blob/master/CONTRIBUTING.md) and [Issue Policy](https://github.com/mlflow/mlflow/blob/master/ISSUE_POLICY.md).
