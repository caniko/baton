"""Summarize observation logs. Never qualify a model or change the release ledger."""

import argparse
import json
from math import ceil, inf, isfinite
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import Field, PositiveInt, TypeAdapter, model_validator

from .contracts import Command, Hash, Money, Text


class Batch(Command):
    deployment: Text
    profile: Literal["localized_edit", "global_restyle"]
    configuration_sha: Hash
    run_sha: Hash
    startup: Literal["cold", "warm"]
    import_ms: int = Field(ge=0)
    # One monotonic clock. Start at the first tracking/control work, not the submit button.
    start_ms: int = Field(ge=0)
    authorized_ms: int = Field(ge=0)
    human_pause_ms: int = Field(ge=0)
    scrubbable_ms: int | None
    usable_shots: int = Field(ge=0, le=5)
    native_size: list[PositiveInt] = Field(min_length=2, max_length=2)
    peak_memory_bytes: PositiveInt
    charged_micros: Money
    retries: int = Field(ge=0)
    stages_ms: dict[str, int] = Field(min_length=1)
    failure: Text | None

    @model_validator(mode="after")
    def timing(self):
        if self.authorized_ms - self.start_ms < self.human_pause_ms or any(
            n < 0 for n in self.stages_ms.values()
        ):
            raise ValueError("Invalid preparation or stage intervals")
        if self.scrubbable_ms is not None and self.scrubbable_ms < self.authorized_ms:
            raise ValueError("Completion precedes authorization")
        if not self.failure and (self.scrubbable_ms is None or self.usable_shots != 5):
            raise ValueError("Incomplete batches need a failure reason")
        return self


def quantiles(values: list[float]):
    result: dict[str, float | str] = {}
    for p in (50, 95):
        x = values[ceil(len(values) * p / 100) - 1]
        result[f"p{p}"] = x if isfinite(x) else "infinite"
    return result


def latency(rows: list[Batch]):
    if len({r.deployment for r in rows}) != 1 or len({r.run_sha for r in rows}) != len(rows):
        raise ValueError("Use one deployment and distinct run receipts")
    out = {}
    for profile in ("localized_edit", "global_restyle"):
        group = [r for r in rows if r.profile == profile]
        if len({r.configuration_sha for r in group}) != 1:
            raise ValueError(f"Provide one frozen configuration for {profile}")
        for startup, minimum in [("warm", 20), ("cold", 3)]:
            sample = [r for r in group if r.startup == startup]
            n = len(sample)
            if n < minimum:
                raise ValueError(f"Need {minimum} {startup} {profile} batches, got {n}")
            dispatch = sorted(
                inf if r.failure or r.scrubbable_ms is None else r.scrubbable_ms - r.authorized_ms
                for r in sample
            )
            machine = sorted(
                inf
                if r.failure or r.scrubbable_ms is None
                else r.scrubbable_ms - r.start_ms - r.human_pause_ms
                for r in sample
            )
            ok = sum(isfinite(value) for value in dispatch)
            rank = ceil(n * 95 / 100) - 1
            out[profile + "/" + startup] = dict(
                batches=n,
                correct=ok,
                charged_micros=sum(r.charged_micros for r in sample),
                peak_memory_bytes=max(r.peak_memory_bytes for r in sample),
                dispatch_to_scrubbable_ms=quantiles(dispatch),
                machine_path_ms=quantiles(machine),
                warm_threshold_met=(
                    ok * 100 >= 95 * n and max(dispatch[rank], machine[rank]) < 180000
                )
                if startup == "warm"
                else None,
            )
    return out


class Rating(Command):
    sequence_sha: Hash
    reviewer: Text
    condition: str = Field(pattern=r"^(original|deterministic|candidate(:[0-9a-f]{64})?)$")
    cohesion: int = Field(ge=1, le=5)
    alignment: int = Field(ge=1, le=5)
    preservation: int = Field(ge=1, le=5)
    unresolved_severe: bool
    observations: Text


def cohesion(rows: list[Rating]):
    reviewers = {r.reviewer for r in rows}
    sequences = {r.sequence_sha for r in rows}
    if len(sequences) < 3 or len(reviewers) != 5:
        raise ValueError("Need at least three sequences and five independent raters")
    out = {}
    for seq in sorted(sequences):
        out[seq] = {}
        paired = [r for r in rows if r.sequence_sha == seq]
        conditions = {r.condition for r in paired}
        if "original" not in conditions or not any(c.startswith("candidate") for c in conditions):
            raise ValueError("Need the original and at least one candidate per sequence")
        for condition in sorted(conditions):
            scores = [r for r in paired if r.condition == condition]
            if len(scores) != 5 or {r.reviewer for r in scores} != reviewers:
                raise ValueError("Missing or duplicate paired ratings")
            joint = sum(min(r.cohesion, r.alignment) >= 4 for r in scores)
            preservation = median(r.preservation for r in scores)
            severe = any(r.unresolved_severe for r in scores)
            out[seq][condition] = dict(
                joint=joint,
                median_preservation=preservation,
                severe=severe,
                threshold_met=joint >= 4 and preservation >= 4 and not severe,
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("latency", "cohesion"))
    parser.add_argument("observations", type=Path, help="JSON array of Batch or Rating records")
    args = parser.parse_args()
    data = args.observations.read_bytes()
    if args.metric == "latency":
        report = latency(TypeAdapter(list[Batch]).validate_json(data))
    else:
        report = cohesion(TypeAdapter(list[Rating]).validate_json(data))
    print(json.dumps(report, indent=2, allow_nan=False))
