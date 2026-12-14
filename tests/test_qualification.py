"""Arithmetic edge cases only, never evidence of inference speed or human approval."""

import pytest
from pydantic import ValidationError

from baton.qualification import Batch, Rating, cohesion, latency


def test_G27_failure_rank_and_preparation():
    rows: list[Batch] = []
    for profile in ("localized_edit", "global_restyle"):
        for i in range(23):
            rows.append(
                Batch(
                    deployment="arithmetic",
                    profile=profile,
                    configuration_sha="a" * 64,
                    run_sha=f"{len(rows):064x}",
                    startup="warm" if i < 20 else "cold",
                    import_ms=20,
                    start_ms=0,
                    authorized_ms=30000,
                    human_pause_ms=10000,
                    scrubbable_ms=189000,
                    usable_shots=5,
                    native_size=[832, 480],
                    peak_memory_bytes=1,
                    charged_micros=100,
                    retries=0,
                    stages_ms={"queue": 1},
                    failure=None,
                )
            )
    with pytest.raises(ValueError):
        latency(rows[:-1])
    with pytest.raises(ValidationError):
        Batch.model_validate({**rows[0].model_dump(), "usable_shots": 4})
    rows[0].failure = "failed QC"
    warm = latency(rows)["localized_edit/warm"]
    assert warm["warm_threshold_met"] and warm["correct"] == 19 and warm["charged_micros"] == 2000
    rows[1].scrubbable_ms = 190000
    warm = latency(rows)["localized_edit/warm"]
    assert not warm["warm_threshold_met"] and warm["machine_path_ms"]["p95"] == 180000
    assert warm["dispatch_to_scrubbable_ms"]["p95"] == 160000
    rows[1].failure = "failed QC"
    assert latency(rows)["localized_edit/warm"]["machine_path_ms"]["p95"] == "infinite"


def test_G28_same_raters_must_meet_both_thresholds():
    rows = [
        Rating(
            sequence_sha=key * 64,
            reviewer=str(i),
            condition=condition,
            cohesion=4,
            alignment=4,
            preservation=4,
            unresolved_severe=False,
            observations="arithmetic only",
        )
        for key in "abc"
        for condition in ("candidate", "original")
        for i in range(5)
    ]
    with pytest.raises(ValueError):
        cohesion(rows[1:] + [rows[-1]])
    rows[0].cohesion = 3
    rows[1].alignment = 3

    def scores():
        return cohesion(rows)["a" * 64]["candidate"]

    assert scores()["joint"] == 3 and not scores()["threshold_met"]
    rows[1].alignment = 5
    assert scores()["threshold_met"]
    rows[2].unresolved_severe = True
    assert not scores()["threshold_met"]
