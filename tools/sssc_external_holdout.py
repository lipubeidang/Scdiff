"""Build a leakage-free ETTh external holdout loader for SSSC evaluation.

The ETTh loaders shipped with ``torch_timeseries`` stop their official test
split at absolute index 14399, even though the downloaded hourly dataset has
additional observations.  This module exposes those later observations while
retaining the experiment's fitted scaler and window semantics.
"""

from __future__ import annotations

import operator
from typing import Any, Dict, Optional, Tuple

from torch.utils.data import DataLoader, Subset
from torch_timeseries.core import TimeseriesSubset
from torch_timeseries.dataloader.wrapper import MultiStepTimeFeatureSet


# ETTHLoader uses 12 months for training, four for validation, and four for
# testing.  The upper bound is exclusive, so the final official test label is
# at absolute index 14399.
ETTH_OFFICIAL_TEST_TARGET_START = 12 * 30 * 24 + 4 * 30 * 24
ETTH_OFFICIAL_TEST_TARGET_STOP = 12 * 30 * 24 + 8 * 30 * 24


def _integer(value: Any, name: str, *, minimum: int) -> int:
    """Return an integer-like value while rejecting booleans and bad bounds."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    result = int(result)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _required_positive_experiment_int(experiment: Any, name: str) -> int:
    if not hasattr(experiment, name):
        raise ValueError(f"experiment is missing required attribute {name!r}")
    return _integer(getattr(experiment, name), f"experiment.{name}", minimum=1)


def build_etth_external_loader(
    experiment: Any,
    target_start: int = ETTH_OFFICIAL_TEST_TARGET_STOP,
    batch_size: Optional[int] = None,
    stride: int = 1,
) -> Tuple[DataLoader, Dict[str, Any]]:
    """Construct an ETTh loader whose first forecast begins at ``target_start``.

    ``target_start`` is an absolute index into ``experiment.dataset``.  Input
    context may precede that index, but every target used by the returned
    loader is at or after it.  Only complete ``pred_len``-step forecasts are
    emitted.

    Parameters
    ----------
    experiment:
        An initialized forecast experiment with ``dataset``, fitted ``scaler``,
        ``windows``, ``horizon``, and ``pred_len`` attributes.
    target_start:
        Absolute index of the first target.  It must be outside the official
        ETTh test-label interval, which ends at index 14399.
    batch_size:
        Evaluation batch size.  ``None`` reuses ``experiment.batch_size``.
    stride:
        Distance between sampled forecast origins.  Values greater than one
        wrap the full window dataset in ``torch.utils.data.Subset``.

    Returns
    -------
    (loader, metadata):
        A deterministic, unshuffled DataLoader and auditable absolute-index
        metadata.  For canonical ETTh1 (length 17420), window 168, horizon 1,
        and prediction length 192, the default loader has 2829 origins.
    """

    if experiment is None:
        raise ValueError("experiment must not be None")
    if not hasattr(experiment, "dataset"):
        raise ValueError("experiment is missing required attribute 'dataset'")
    if not hasattr(experiment, "scaler"):
        raise ValueError("experiment is missing required attribute 'scaler'")

    dataset = experiment.dataset
    scaler = experiment.scaler
    if dataset is None:
        raise ValueError("experiment.dataset must not be None")
    if scaler is None:
        raise ValueError("experiment.scaler must be fitted and must not be None")

    try:
        dataset_length = len(dataset)
    except (TypeError, AttributeError) as exc:
        raise ValueError("experiment.dataset must define a valid length") from exc
    dataset_length = _integer(dataset_length, "len(experiment.dataset)", minimum=1)

    window = _required_positive_experiment_int(experiment, "windows")
    horizon = _required_positive_experiment_int(experiment, "horizon")
    pred_len = _required_positive_experiment_int(experiment, "pred_len")
    target_start = _integer(target_start, "target_start", minimum=0)
    stride = _integer(stride, "stride", minimum=1)

    if batch_size is None:
        if not hasattr(experiment, "batch_size"):
            raise ValueError(
                "batch_size is None and experiment has no 'batch_size' attribute"
            )
        resolved_batch_size = _integer(
            experiment.batch_size, "experiment.batch_size", minimum=1
        )
    else:
        resolved_batch_size = _integer(batch_size, "batch_size", minimum=1)

    num_workers = _integer(
        getattr(experiment, "num_worker", 0), "experiment.num_worker", minimum=0
    )

    if target_start < ETTH_OFFICIAL_TEST_TARGET_STOP:
        raise ValueError(
            "target_start overlaps the official ETTh test-label region: "
            f"expected >= {ETTH_OFFICIAL_TEST_TARGET_STOP}, got {target_start}"
        )

    # MultiStepTimeFeatureSet starts a target at
    # subset_start + window + horizon - 1 + local_index.
    context_start = target_start - window - horizon + 1
    if context_start < 0:
        raise ValueError(
            "target_start does not leave enough history for window+horizon: "
            f"context_start would be {context_start}"
        )
    if target_start >= dataset_length:
        raise ValueError(
            f"target_start {target_start} is outside dataset length {dataset_length}"
        )
    if target_start + pred_len > dataset_length:
        raise ValueError(
            "no complete forecast fits after target_start: "
            f"need target indices through {target_start + pred_len - 1}, "
            f"but dataset ends at {dataset_length - 1}"
        )

    for attribute in ("data", "df", "dates", "num_features", "freq"):
        if not hasattr(dataset, attribute):
            raise ValueError(
                f"experiment.dataset is missing TimeseriesSubset attribute {attribute!r}"
            )
    for attribute in ("data", "df", "dates"):
        try:
            attribute_length = len(getattr(dataset, attribute))
        except TypeError as exc:
            raise ValueError(f"experiment.dataset.{attribute} has no valid length") from exc
        if attribute_length != dataset_length:
            raise ValueError(
                f"dataset {attribute} length {attribute_length} does not match "
                f"dataset length {dataset_length}"
            )

    data_loader_state = getattr(experiment, "dataloader", None)
    time_enc = getattr(data_loader_state, "time_enc", 3)
    if isinstance(time_enc, bool):
        raise ValueError("dataloader.time_enc must be an integer, not bool")
    try:
        time_enc = int(operator.index(time_enc))
    except TypeError as exc:
        raise ValueError("dataloader.time_enc must be an integer") from exc

    external_subset = TimeseriesSubset(
        dataset, range(context_start, dataset_length)
    )
    window_dataset = MultiStepTimeFeatureSet(
        external_subset,
        scaler=scaler,
        time_enc=time_enc,
        window=window,
        horizon=horizon,
        steps=pred_len,
        freq=dataset.freq,
        single_variate=False,
        scaler_fit=False,
    )

    full_origins = dataset_length - target_start - pred_len + 1
    if len(window_dataset) != full_origins:
        raise RuntimeError(
            "internal origin-count mismatch: "
            f"expected {full_origins}, constructed {len(window_dataset)}"
        )

    sampled_offsets = range(0, full_origins, stride)
    if stride == 1:
        loader_dataset = window_dataset
    else:
        loader_dataset = Subset(window_dataset, sampled_offsets)

    origins = len(sampled_offsets)
    if origins <= 0:  # Defensive: complete-forecast checks above imply positive.
        raise RuntimeError("external loader unexpectedly contains no origins")
    last_origin = target_start + sampled_offsets[-1]
    sampled_target_end = last_origin + pred_len - 1
    if sampled_target_end >= dataset_length:
        raise RuntimeError("constructed target range exceeds the source dataset")

    loader = DataLoader(
        loader_dataset,
        batch_size=resolved_batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    official_test_range = [
        ETTH_OFFICIAL_TEST_TARGET_START,
        ETTH_OFFICIAL_TEST_TARGET_STOP - 1,
    ]
    no_overlap = target_start >= ETTH_OFFICIAL_TEST_TARGET_STOP
    metadata: Dict[str, Any] = {
        "dataset_name": str(getattr(dataset, "name", type(dataset).__name__)),
        "dataset_length": dataset_length,
        "window": window,
        "horizon": horizon,
        "pred_len": pred_len,
        "stride": stride,
        "batch_size": resolved_batch_size,
        "context_absolute_range": [context_start, dataset_length - 1],
        "target_absolute_range": [target_start, dataset_length - 1],
        "sampled_target_absolute_range": [target_start, sampled_target_end],
        "origin_absolute_range": [target_start, last_origin],
        "origins": origins,
        "full_origins": full_origins,
        "official_test_target_absolute_range": official_test_range,
        "no_official_test_label_overlap": no_overlap,
    }
    return loader, metadata


__all__ = [
    "ETTH_OFFICIAL_TEST_TARGET_START",
    "ETTH_OFFICIAL_TEST_TARGET_STOP",
    "build_etth_external_loader",
]
