"""Model registry: every trained model is registered, only the gate moves the champion alias.

``MlflowRegistry`` is the real registry (MLflow Model Registry on DagsHub, registered model
REGISTRY_COLLECTION, alias CHAMPION_ALIAS). ``LocalRegistry`` keeps the same contract in a
plain folder, it is a test double for the gate tests only. A model is a folder with
``model.txt`` (LightGBM booster) and ``model.json`` (metadata: feature columns, targets,
training period, data revision, Git commit, scores).
"""

import json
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
