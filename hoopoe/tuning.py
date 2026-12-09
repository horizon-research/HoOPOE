"""
Tuning a HoOPOE configuration for a pipeline.

`tune` searches the weights of a configuration, together with any hyperparameters the user adds, with Ax's default Bayesian optimization.
Each trial calls the user's objective, which trains with the proposed configuration and returns its renders and their references.
The tuner scores the renders with a perceptual metric, ColorVideoVDP by default, and never differentiates through the objective.

`write_temporal_candidates` supports choosing temporal weights by eye.
It writes one loadable configuration per quasi-random temporal weighting.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import torch
from ax import Client, RangeParameterConfig
from pydantic import BaseModel, ConfigDict

from .config import HoopoeConfig, SpatialLevel, TemporalLevel
from .metrics import CVVDP, Metric

logger = logging.getLogger(__name__)

AX_FILE = "ax.json"
BEST_FILE = "best.json"


class FloatRange(BaseModel):
    """
    A tunable float in [low, high].

    Attributes:
        low: Lower bound.
        high: Upper bound.
        log: Whether to search on a log scale, which needs low > 0.
    """

    model_config = ConfigDict(frozen=True)
    low: float
    high: float
    log: bool = False


def _center(r: FloatRange) -> float:
    """The center of a range: the geometric mean on a log scale, else the arithmetic mean."""
    return math.sqrt(r.low * r.high) if r.log else (r.low + r.high) / 2


@dataclass(frozen=True)
class _SearchSpace:
    """
    What `tune` varies: weights of `config` and the extra hyperparameters.

    Attributes:
        config: Fixes the color spaces, the levels and any weights not searched.
        spatial: Range shared by every spatial weight, or None to keep config's.
        temporal: Range shared by every temporal weight, or None to keep config's.
        extra: The user's own hyperparameters, such as a learning rate.
    """

    config: HoopoeConfig
    spatial: FloatRange | None
    temporal: FloatRange | None
    extra: Mapping[str, FloatRange]

    def weight_parameters(self) -> dict[str, FloatRange]:
        """
        Ranges of the searched weights: spatial{s}_{c} for channel c at spatial level s, then temporal{t} for temporal level t.
        """
        params: dict[str, FloatRange] = {}
        if self.spatial is not None:
            for s in range(len(self.config.spatial)):
                for c in range(3):
                    params[f"spatial{s}_{c}"] = self.spatial
        if self.temporal is not None:
            for t in range(len(self.config.temporal)):
                params[f"temporal{t}"] = self.temporal
        return params

    def parameters(self) -> dict[str, FloatRange]:
        """
        Ranges of every searched value: the weights, then the extra names.
        """
        return {**self.weight_parameters(), **self.extra}

    def missing_fixed_weights(self) -> bool:
        """Whether a weight group that is not searched has a level without weights."""
        return (self.spatial is None and any(level.weights is None for level in self.config.spatial)) or (
            self.temporal is None and any(level.weight is None for level in self.config.temporal)
        )

    def warm_start(self) -> dict[str, float] | None:
        """
        The template's searched weights, clamped into their ranges, with every extra hyperparameter at the center of its range; None unless every searched weight is set.
        """
        values: dict[str, float | None] = {}
        if self.spatial is not None:
            for s, level in enumerate(self.config.spatial):
                for c in range(3):
                    values[f"spatial{s}_{c}"] = None if level.weights is None else level.weights[c]
        if self.temporal is not None:
            for t, level in enumerate(self.config.temporal):
                values[f"temporal{t}"] = level.weight
        if any(v is None for v in values.values()):
            return None
        ranges = self.weight_parameters()
        weights = {name: min(max(v, ranges[name].low), ranges[name].high) for name, v in values.items()}
        return {**weights, **{name: _center(r) for name, r in self.extra.items()}}

    def split(
        self, params: Mapping[str, float]
    ) -> tuple[HoopoeConfig, dict[str, float]]:
        """
        Turns one Ax parameterization into a configuration and the extra values.
        """
        spatial, temporal = self.config.spatial, self.config.temporal
        if self.spatial is not None:
            spatial = tuple(
                SpatialLevel(
                    weights=tuple(float(params[f"spatial{s}_{c}"]) for c in range(3)),
                    scale=level.scale,
                    sigma=level.sigma,
                )
                for s, level in enumerate(spatial)
            )
        if self.temporal is not None:
            temporal = tuple(
                TemporalLevel(
                    weight=float(params[f"temporal{t}"]),
                    scale=level.scale,
                    sigma=level.sigma,
                )
                for t, level in enumerate(temporal)
            )
        config = self.config.model_copy(
            update={"spatial": spatial, "temporal": temporal}
        )
        return config, {name: float(params[name]) for name in self.extra}


Objective = Callable[
    [HoopoeConfig, Mapping[str, float], torch.device | None],
    tuple[torch.Tensor, torch.Tensor],
]
"""Trains with a configuration and the extra hyperparameters on a device, and returns (renders, references)."""


@dataclass
class TuningResult:
    """The outcome of `tune`.

    Attributes:
        config: Best configuration; its metadata holds score, trial and extra values.
        extra: Best values of the extra hyperparameters.
        score: Best observed mean score of the metric, in its own units.
        client: The Ax client, for inspection.
    """

    config: HoopoeConfig
    extra: dict[str, float]
    score: float
    client: Client


def _write_atomically(path: Path, write: Callable[[str], None]) -> None:
    """Writes a file through a temporary file and a rename, so no crash or reader sees it partly written."""
    tmp = path.with_name(path.name + ".tmp")
    write(str(tmp))
    os.replace(tmp, path)


def _new_client(
    parameters: Mapping[str, FloatRange], maximize: bool, seed: int | None
) -> Client:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(
                name=name,
                bounds=(r.low, r.high),
                parameter_type="float",
                scaling="log" if r.log else "linear",
            )
            for name, r in parameters.items()
        ]
    )
    client.configure_optimization(objective="score" if maximize else "-score")
    client.configure_generation_strategy(initialization_random_seed=seed)
    return client


def _statuses(client: Client) -> dict[int, str]:
    """Maps every trial index to its status name, such as COMPLETED or RUNNING."""
    summary = client.summarize()
    if len(summary) == 0:
        return {}
    return dict(zip(summary["trial_index"].tolist(), summary["trial_status"].tolist()))


def _best(client: Client, space: _SearchSpace) -> TuningResult:
    params, values, trial, _ = client.get_best_parameterization(
        use_model_predictions=False
    )
    config, extra = space.split(params)
    score = float(values["score"][0])
    metadata = {
        **space.config.metadata,
        "score": score,
        "trial": int(trial),
        "extra": extra,
    }
    return TuningResult(
        config.model_copy(update={"metadata": metadata}), extra, score, client
    )


def _run_on(objective: Objective, candidate: HoopoeConfig, values: dict[str, float],
            device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs one trial in a worker thread, with `device` as the thread's current CUDA device."""
    if device.type != "cuda":
        return objective(candidate, values, device)
    with torch.cuda.device(device):
        return objective(candidate, values, device)


def tune(
    objective: Objective,
    config: HoopoeConfig,
    n_trials: int,
    directory: str | os.PathLike,
    *,
    extra: Mapping[str, FloatRange] | None = None,
    spatial: FloatRange | None = FloatRange(low=1e-4, high=1.0, log=True),
    temporal: FloatRange | None = None,
    metric: Metric = CVVDP(),
    layout: str = "...CHW",
    devices: Sequence[str | torch.device] | None = None,
    seed: int | None = None,
) -> TuningResult:
    """
    Tunes the weights of a configuration for the renders of an objective.

    Each trial calls objective(candidate, extra_values, device) and scores the returned renders against their references with `metric`, averaged over batch items.
    Bayesian optimization (Ax) then proposes the next candidate.
    The first trial of a new study uses the weights of `config` if every searched weight is set, and the center of the search ranges otherwise.

    Args:
        objective: Trains with the given configuration on the given device and returns the renders and their references, both laid out as `layout` in the configuration's input space and on the same device.
            The metric scores them on that device.
        config: The template to tune.
            Its color spaces, levels and any weights left out of the search stay fixed.
            Searched weights may be None; when all of them are set, they form the first trial.
        n_trials: Number of completed trials to reach.
        directory: Folder for the study's state and best.json.
            Calling tune again with the same folder resumes the study.
        extra: The user's own hyperparameters to search, by name.
            Their values reach the objective as its second argument.
        spatial: Range of every spatial weight, or None to keep config's.
        temporal: Range of every temporal weight, or None to keep config's.
        metric: Scores the renders against their references.
        layout: Axis letters of the renders and references, as for `Hoopoe`.
        devices: Devices to run trials on in parallel, one trial per device.
            Without devices, trials run one at a time and the objective receives device=None.
        seed: Seeds the quasi-random initialization only.

    Returns:
        The best configuration, its score and the best extra hyperparameters.

    Raises:
        ValueError: If an extra name collides with a weight name, or a level whose weights are not searched has no weights.
    """
    space = _SearchSpace(config, spatial, temporal, dict(extra or {}))
    collisions = sorted(set(space.weight_parameters()) & set(space.extra))
    if collisions:
        raise ValueError(
            f"extra hyperparameters {collisions} collide with weight names"
        )
    if space.missing_fixed_weights():
        raise ValueError("levels whose weights are not searched need weights in config")

    directory = Path(directory)
    ax_path = directory / AX_FILE
    pending: tuple[int, dict[str, float]] | None = None
    if ax_path.exists():
        client = Client.load_from_json_file(str(ax_path))
        for index, status in _statuses(client).items():
            if status == "RUNNING":
                client.mark_trial_failed(index, failed_reason="interrupted")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        client = _new_client(space.parameters(), metric.higher_is_better, seed)
        warm = space.warm_start()
        if warm is not None:
            pending = (client.attach_trial(warm), warm)
    _write_atomically(ax_path, client.save_to_json_file)

    def next_trial() -> tuple[int, HoopoeConfig, dict[str, float]]:
        nonlocal pending
        if pending is not None:
            (index, params), pending = pending, None
            return index, *space.split(params)
        ((index, params),) = client.get_next_trials(max_trials=1).items()
        _write_atomically(ax_path, client.save_to_json_file)
        return index, *space.split(params)

    def finish(index: int, candidate: HoopoeConfig, renders: torch.Tensor,
               references: torch.Tensor) -> None:
        score = float(metric(renders, references, candidate.input_space, layout).mean())
        client.complete_trial(index, raw_data={"score": score})
        _write_atomically(ax_path, client.save_to_json_file)
        _write_atomically(directory / BEST_FILE, _best(client, space).config.save)
        logger.info("trial %d: score %.6g", index, score)

    completed = sum(s == "COMPLETED" for s in _statuses(client).values())
    if devices is None:
        while completed < n_trials:
            index, candidate, values = next_trial()
            finish(index, candidate, *objective(candidate, values, None))
            completed += 1
        return _best(client, space)

    free = [torch.device(d) for d in devices]
    running: dict[Future, tuple[int, HoopoeConfig, torch.device]] = {}
    with ThreadPoolExecutor(max_workers=len(free)) as pool:
        while completed < n_trials:
            while free and completed + len(running) < n_trials:
                index, candidate, values = next_trial()
                device = free.pop()
                future = pool.submit(_run_on, objective, candidate, values, device)
                running[future] = (index, candidate, device)
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                index, candidate, device = running.pop(future)
                finish(index, candidate, *future.result())
                completed += 1
                # The device takes a new trial only after its renders are scored.
                free.append(device)

    return _best(client, space)


def write_temporal_candidates(
    directory: str | os.PathLike,
    config: HoopoeConfig,
    n: int = 50,
    levels: int = 3,
    low: float = 0.01,
    high: float = 1.0,
    seed: int = 0,
) -> list[Path]:
    """
    Writes one folder per Sobol-sampled temporal weighting.

    Each folder, directory/c000 onward, holds a hoopoe.json equal to config with `levels` temporal weights drawn log-uniformly in [low, high] and normalized to sum to one.
    Render stimuli into each folder and choose among them by eye.
    The candidate's index goes into its metadata.

    THIS IS A PLACEHOLDER!
    We will add the 2-IFC Unity app to this repo soon.

    Args:
        directory: Parent folder of the candidates; created if missing.
        config: Fixes everything except the temporal weights.
            Its temporal levels keep their scale and sigma; levels beyond them use the defaults.
        n: Number of candidates.
        levels: Number of temporal levels per candidate.
        low: Lower bound of the raw weights, before normalization.
        high: Upper bound of the raw weights, before normalization.
        seed: Seed of the scrambled Sobol sequence.

    Returns:
        The candidate folders in order.
    """
    u = torch.quasirandom.SobolEngine(levels, scramble=True, seed=seed).draw(
        n, dtype=torch.float64
    )
    raw = torch.exp(math.log(low) + u * (math.log(high) - math.log(low)))
    weights = raw / raw.sum(dim=1, keepdim=True)
    template = config.temporal + tuple(
        TemporalLevel() for _ in range(levels - len(config.temporal))
    )
    folders = []
    for i, row in enumerate(weights.tolist()):
        folder = Path(directory) / f"c{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        candidate = config.model_copy(
            update={
                "temporal": tuple(
                    level.model_copy(update={"weight": w})
                    for level, w in zip(template, row)
                ),
                "metadata": {**config.metadata, "candidate": i},
            }
        )
        candidate.save(folder / "hoopoe.json")
        folders.append(folder)
    return folders
