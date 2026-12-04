"""Model registry: every trained model is registered, only the gate moves the champion alias.

    python -m nectarflow.training.registry champion              # show the champion
    python -m nectarflow.training.registry set-champion v3       # rollback: move the alias by hand
    ... --offline                                                # local MLflow store in DATA_DIR

``MlflowRegistry`` is the real registry (MLflow Model Registry on DagsHub, registered model
REGISTRY_COLLECTION, alias CHAMPION_ALIAS). ``LocalRegistry`` keeps the same contract in a
plain folder, it is a test double for the gate tests only. A model is a folder with
``model.txt`` (LightGBM booster) and ``model.json`` (metadata: feature columns, targets,
training period, data revision, Git commit, scores).
"""

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from nectarflow.common.config import CHAMPION_ALIAS, REGISTRY_COLLECTION

MODEL_FILE = "model.txt"
META_FILE = "model.json"
MODEL_ARTIFACT = "model"  # artifact folder of the model inside its MLflow run


@dataclass(frozen=True)
class RegisteredModel:
    version: str
    path: Path
    meta: dict[str, Any]


def read_model_dir(path: Path, version: str) -> RegisteredModel:
    return RegisteredModel(version, path, json.loads((path / META_FILE).read_text()))


class Registry(Protocol):
    def champion(self) -> RegisteredModel | None: ...

    def register(self, model_dir: Path, promote: bool) -> str: ...

    def set_champion(self, version: str) -> None: ...


class LocalRegistry:
    """``<root>/v<N>/`` per model and ``<root>/champion`` holding the champion's version."""

    def __init__(self, root: Path):
        self.root = root

    def champion(self) -> RegisteredModel | None:
        pointer = self.root / CHAMPION_ALIAS
        if not pointer.exists():
            return None
        version = pointer.read_text().strip()
        return read_model_dir(self.root / version, version)

    def set_champion(self, version: str) -> None:
        if not (self.root / version / META_FILE).exists():
            raise ValueError(f"no registered model {version} in {self.root}")
        (self.root / CHAMPION_ALIAS).write_text(version)

    def register(self, model_dir: Path, promote: bool) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        version = f"v{sum(1 for p in self.root.glob('v*') if p.is_dir())}"
        shutil.copytree(model_dir, self.root / version)
        if promote:
            (self.root / CHAMPION_ALIAS).write_text(version)
        return version


class MlflowRegistry:
    """MLflow Model Registry: the model folder is an artifact of the run, every model becomes a
    version of the registered model REGISTRY_COLLECTION, the champion is an alias on one version.

    Tracking and registry use the same server (``MLFLOW_TRACKING_URI``, DagsHub in production,
    a local file store in tests and offline runs). Versions are counted 1, 2, ... by MLflow and
    shown as ``v1``, ``v2``, ... like in ``LocalRegistry``.
    """

    def __init__(self, cache_dir: Path, name: str = REGISTRY_COLLECTION):
        from mlflow import MlflowClient

        self.client = MlflowClient()
        self.cache_dir = cache_dir
        self.name = name

    def champion(self) -> RegisteredModel | None:
        import mlflow
        from mlflow.exceptions import MlflowException

        try:
            model = self.client.get_registered_model(self.name)
        except MlflowException as err:
            # Only "does not exist" means there is no champion yet. A network or auth error
            # must not look like an empty registry.
            if err.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        number = model.aliases.get(CHAMPION_ALIAS)
        if number is None:
            return None
        version = self.client.get_model_version(self.name, str(number))
        path = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=version.source, dst_path=str(self.cache_dir / "champion")
            )
        )
        return read_model_dir(path, f"v{version.version}")

    def set_champion(self, version: str) -> None:
        """Move the alias by hand (rollback). Fails if the version is not registered."""
        number = version.removeprefix("v")
        if not number.isdigit():
            raise ValueError(f"version must look like v3, got {version!r}")
        self.client.get_model_version(self.name, number)  # raises if it does not exist
        self.client.set_registered_model_alias(self.name, CHAMPION_ALIAS, number)

    def register(self, model_dir: Path, promote: bool) -> str:
        import mlflow
        from mlflow.exceptions import MlflowException

        run = mlflow.active_run()
        if run is None:
            raise RuntimeError("register() needs an active MLflow run")
        # One model per run, a second one would overwrite the artifact the first version points at.
        if self.client.list_artifacts(run.info.run_id, MODEL_ARTIFACT):
            raise RuntimeError("this MLflow run already holds a registered model")
        mlflow.log_artifacts(str(model_dir), artifact_path=MODEL_ARTIFACT)
        try:
            self.client.get_registered_model(self.name)
        except MlflowException as err:
            if err.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            self.client.create_registered_model(self.name)
        meta = json.loads((model_dir / META_FILE).read_text())
        version = self.client.create_model_version(
            self.name,
            source=f"{run.info.artifact_uri}/{MODEL_ARTIFACT}",
            run_id=run.info.run_id,
            tags={k: str(meta[k]) for k in ("train_end", "data_revision", "git_commit") if k in meta},
        )
        # Every model is registered. An alias points at one version, so setting "champion"
        # moves it away from the old champion.
        if promote:
            self.client.set_registered_model_alias(self.name, CHAMPION_ALIAS, version.version)
        return f"v{version.version}"


def use_local_store(data_dir: Path) -> None:
    """Tracking and registry in a local MLflow file store, for runs without a server."""
    import mlflow

    # The file store is in maintenance mode in MLflow 3, it is enough for a local run.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    local = (data_dir / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(local)
    mlflow.set_registry_uri(local)  # never split from tracking by a stray MLFLOW_REGISTRY_URI


def connect(offline: bool, data_dir: Path) -> bool:
    """Use the local store for --offline, else require a server. False if none is configured."""
    if offline:
        use_local_store(data_dir)
        return True
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    import tempfile

    from nectarflow.common.config import Settings

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["champion", "set-champion"])
    p.add_argument("version", nargs="?", help="set-champion: version to promote, e.g. v3")
    p.add_argument("--offline", action="store_true", help="local MLflow store in DATA_DIR/mlruns")
    args = p.parse_args(argv)
    if args.command == "set-champion" and not args.version:
        print("set-champion needs a version, e.g. v3", file=sys.stderr)
        return 2
    if not connect(args.offline, Settings.from_env().data_dir):
        print("MLFLOW_TRACKING_URI is not set (use --offline for the local store)", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        registry = MlflowRegistry(Path(tmp))
        if args.command == "set-champion":
            registry.set_champion(args.version)
        champion = registry.champion()
        print(f"champion: {champion.version if champion else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
