"""
Lightweight MLflow experiment-tracking wrapper for the Wave 2 pipeline.

All MLflow interaction is isolated here so the model and analysis code only
import this module and call a handful of clearly-named functions. Every public
function is defensive: if MLflow is not installed, or no run is active, or a
diagnostic cannot be computed, the call becomes a no-op and the surrounding
model code keeps running. Tracking should never crash the science.

Runs are recorded under the experiment ``dc_rodent_wave2`` in a repo-local
``mlruns/`` store, so ``./mlflow_ui.sh`` shows the same runs the pipeline wrote.

See ``docs/research_integration_roadmap.md`` Wave 2 for the model context.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.paths import OUTPUTS_DIR, REPO_ROOT

EXPERIMENT_NAME = "dc_rodent_wave2"
TRACKING_URI = f"file:{REPO_ROOT / 'mlruns'}"
RHAT_WARN_THRESHOLD = 1.01
OBSERVED_VAR = "complaints_observed"

# Keep the lightweight repo-local ``./mlruns`` file store (the design the
# researcher's ``mlflow_ui.sh`` expects). MLflow 3.x gates the file backend
# behind this opt-out flag; set it before import so the store is usable.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# MLflow is an optional dependency: the pipeline must run without it.
try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only when mlflow is absent
    mlflow = None  # type: ignore[assignment]
    _MLFLOW_AVAILABLE = False


def is_available() -> bool:
    """Return True if MLflow is importable and tracking can be used."""
    return _MLFLOW_AVAILABLE


def _active() -> bool:
    """True when MLflow is available and a run is currently open."""
    return _MLFLOW_AVAILABLE and mlflow.active_run() is not None


@contextlib.contextmanager
def start_run(run_name: str | None = None):
    """Open an MLflow run under the ``dc_rodent_wave2`` experiment.

    Use as a context manager::

        with tracking.start_run("wave2-fit") as run:
            tracking.log_model_params(...)

    If MLflow is unavailable the context still works — it simply yields ``None``
    and performs no tracking, so callers need no special-casing.
    """
    if not _MLFLOW_AVAILABLE:
        yield None
        return
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name=run_name) as run:
            yield run
    except Exception as exc:  # never let tracking setup break the model run
        print(f"  [tracking] MLflow run could not start ({exc}); continuing untracked")
        yield None


def tag_run(wave: str = "wave2") -> None:
    """Tag the active run with git commit, branch, wave number, and timestamp."""
    if not _active():
        return
    tags = {
        "wave": wave,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
    }
    with contextlib.suppress(Exception):
        mlflow.set_tags({k: v for k, v in tags.items() if v is not None})


def log_panel_metadata(df) -> None:
    """Log panel shape/coverage stats: tracts, quarters, rows, zeros, dates, ACS."""
    if not _active():
        return
    with contextlib.suppress(Exception):
        unit_col = "GEOID" if "GEOID" in df.columns else df.columns[0]
        n_rows = int(len(df))
        params = {
            "n_tracts": int(df[unit_col].nunique()),
            "n_quarters": int(df["quarter"].nunique()),
            "n_rows": n_rows,
        }
        metrics = {
            "pct_zeros": float((df["complaint_count"] == 0).mean()) if n_rows else 0.0,
        }
        if "poverty_rate" in df.columns:
            metrics["acs_coverage_pct"] = float(df["poverty_rate"].notna().mean())
        else:
            metrics["acs_coverage_pct"] = 0.0
        if "quarter" in df.columns and n_rows:
            params["date_start"] = str(df["quarter"].min())
            params["date_end"] = str(df["quarter"].max())
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def log_model_params(model_config: dict) -> None:
    """Log model hyperparameters (draws, tune, chains, target_accept, priors, …)."""
    if not _active():
        return
    with contextlib.suppress(Exception):
        flat = {}
        for key, value in model_config.items():
            if isinstance(value, (list, tuple)):
                value = ",".join(str(v) for v in value)
            flat[key] = value
        mlflow.log_params(flat)


def log_convergence(idata, var_names=None) -> None:
    """Log per-variable R-hat (max/mean) and bulk-ESS (min/mean) from an InferenceData.

    Tags the run ``convergence_warning=true`` if any R-hat exceeds 1.01.

    ``var_names`` restricts the computation — pass it to exclude large
    deterministics (e.g. a per-cell ``log_activity`` field), since R-hat over a
    very wide array can spike memory enough to OOM-kill the process.
    """
    if not _active():
        return
    try:
        import arviz as az

        rhat_vals = _flatten_dataset(az.rhat(idata, var_names=var_names))
        ess_vals = _flatten_dataset(az.ess(idata, method="bulk", var_names=var_names))
    except Exception as exc:
        print(f"  [tracking] convergence diagnostics skipped ({exc})")
        return

    with contextlib.suppress(Exception):
        metrics = {}
        if rhat_vals.size:
            metrics["rhat_max"] = float(np.nanmax(rhat_vals))
            metrics["rhat_mean"] = float(np.nanmean(rhat_vals))
        if ess_vals.size:
            metrics["ess_bulk_min"] = float(np.nanmin(ess_vals))
            metrics["ess_bulk_mean"] = float(np.nanmean(ess_vals))
        if metrics:
            mlflow.log_metrics(metrics)
        if rhat_vals.size and np.nanmax(rhat_vals) > RHAT_WARN_THRESHOLD:
            mlflow.set_tag("convergence_warning", "true")


def log_ppc_metrics(idata, obs, observed_var: str = OBSERVED_VAR) -> None:
    """Log posterior-predictive metrics: zero fractions, mean/std, and RMSE.

    ``idata`` must carry a ``posterior_predictive`` group for ``observed_var``
    (as returned by ``posterior_predictive_check``); ``obs`` is the observed
    count array.
    """
    if not _active():
        return
    try:
        replicated = np.asarray(idata.posterior_predictive[observed_var].values)
        observed = np.asarray(obs)
        # Mean prediction per observation, collapsing chain & draw dims.
        pred_mean_per_obs = replicated.reshape(-1, replicated.shape[-1]).mean(axis=0)
        rmse = float(np.sqrt(np.mean((pred_mean_per_obs - observed) ** 2)))
        metrics = {
            "ppc_zero_frac_observed": float((observed == 0).mean()),
            "ppc_zero_frac_predicted": float((replicated == 0).mean()),
            "ppc_mean_observed": float(observed.mean()),
            "ppc_mean_predicted": float(replicated.mean()),
            "ppc_std_observed": float(observed.std()),
            "ppc_std_predicted": float(replicated.std()),
            "ppc_rmse": rmse,
        }
    except Exception as exc:
        print(f"  [tracking] PPC metrics skipped ({exc})")
        return
    with contextlib.suppress(Exception):
        mlflow.log_metrics(metrics)


def log_hotspot_comparison(df) -> None:
    """Log top-10 hotspot rank stability as a Spearman correlation metric.

    ``df`` is the before/after rank comparison frame (``raw_rank`` /
    ``adjusted_rank`` columns). The metric is the Spearman correlation between
    raw and bias-corrected ranks over the top-10 raw hotspots — 1.0 means the
    correction left the leaderboard order untouched.
    """
    if not _active():
        return
    try:
        from scipy.stats import spearmanr

        top = df.sort_values("raw_rank").head(10)
        raw = top["raw_rank"].to_numpy(dtype=float)
        adj = top["adjusted_rank"].to_numpy(dtype=float)
        rho, _ = spearmanr(raw, adj)
        rho = float(rho) if np.isfinite(rho) else 0.0
    except Exception as exc:
        print(f"  [tracking] hotspot comparison skipped ({exc})")
        return
    with contextlib.suppress(Exception):
        mlflow.log_metric("hotspot_top10_rank_spearman", rho)


def log_metrics(metrics: dict) -> None:
    """Log an arbitrary dict of scalar metrics to the active run (safe no-op otherwise)."""
    if not _active():
        return
    with contextlib.suppress(Exception):
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


def log_artifacts(outputs_dir: Path | str = OUTPUTS_DIR) -> None:
    """Log every file in ``outputs_dir`` (traces, CSVs, plots) as run artifacts."""
    if not _active():
        return
    outputs_dir = Path(outputs_dir)
    if not outputs_dir.is_dir():
        return
    with contextlib.suppress(Exception):
        for path in sorted(outputs_dir.iterdir()):
            if path.is_file() and path.name != ".gitkeep":
                with contextlib.suppress(Exception):
                    mlflow.log_artifact(str(path), artifact_path="outputs")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _flatten_dataset(ds) -> np.ndarray:
    """Flatten all variables of an xarray Dataset into a single 1-D value array."""
    chunks = [np.asarray(ds[v].values).ravel() for v in ds.data_vars]
    if not chunks:
        return np.asarray([])
    return np.concatenate(chunks)


def _git(*args: str) -> str | None:
    """Return the stripped output of a ``git`` command, or None on failure."""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:
        return None
    return None
