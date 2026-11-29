"""Spawned CPU workers exercise the same request/result queue protocol as Kaggle."""
import pytest

from code_watermarking.final_run.training import policy_hash
from code_watermarking.final_run.workers import InferencePool, _synthetic_worker
from code_watermarking.phase3.policy import SweetStrengthPolicy


def job(name, *, arm="sweet_fixed:2", task=7, seed=700, slot=0):
    return {"kind": "benchmark", "job_id": name, "row": {"task_id": task},
            "task_slot": slot, "seed": seed, "arm": arm}


def pool(spec=None, *, two=False, timeout=3):
    return InferencePool(spec or {}, gpu_ids=(0, 1) if two else (0,),
                         target=_synthetic_worker, startup_timeout=30, job_timeout=timeout)


def test_previous_duplicate_response_cannot_contaminate_new_dispatch():
    # Before request IDs, this second dispatch raised "Unexpected or duplicate worker result".
    executor = pool({"duplicate_result": True})
    try:
        assert executor.run_jobs([job("first")])["first"][0]["seed"] == 700
        first_request = next(iter(executor.retired_requests))
        assert executor.run_jobs([job("second", seed=701)])["second"][0]["seed"] == 701
        assert len(executor.retired_requests) == 2
        assert executor.stale_messages[0]["request_id"] == first_request
    finally:
        executor.close()


def test_repeated_task_and_seed_across_arms_and_out_of_order_completion():
    executor = pool({"slow_first": True}, two=True)
    try:
        work = [job("fixed:7:700", slot=0), job("adaptive:7:700",
                arm="sweet_initial", slot=1)]
        result = executor.run_jobs(work)
        assert set(result) == {"fixed:7:700", "adaptive:7:700"}
        assert all(item[0]["seed"] == 700 for item in result.values())
        assert executor.worker_count == 2
    finally:
        executor.close()


def test_duplicate_submission_is_rejected_before_dispatch():
    executor = pool()
    try:
        with pytest.raises(ValueError, match="Duplicate worker job identifier"):
            executor.run_jobs([job("same"), job("same", arm="green_red")])
    finally:
        executor.close()


def test_old_sync_control_message_is_distinguished_from_job_result():
    executor = pool({"duplicate_sync": True})
    policy = SweetStrengthPolicy(4)
    try:
        result = executor.run_jobs([job("current")], policy=policy,
                                   policy_sha256=policy_hash(policy))
        assert set(result) == {"current"}
        assert any(item["type"] == "sync_ok" for item in executor.stale_messages)
    finally:
        executor.close()


@pytest.mark.parametrize("spec", [{"crash_second": True}, {"missing_second": True},
                                  {"fail_job_on_second": True}])
def test_worker_crash_timeout_or_error_restarts_on_fresh_single_queue(spec):
    executor = pool(spec, two=True, timeout=1)
    old_queue = executor.responses
    try:
        work = [job("gpu0", slot=0), job("gpu1", slot=1)]
        assert set(executor.run_jobs(work)) == {"gpu0", "gpu1"}
        assert executor.worker_count == 1
        assert executor.responses is not old_queue
        assert executor.report()["worker_failures"][0]["to_workers"] == 1
    finally:
        executor.close()
    assert executor.responses is None
    assert executor.processes == []


def test_parent_policy_hash_is_verified_before_dispatch():
    executor = pool()
    try:
        with pytest.raises(ValueError, match="Parent policy hash mismatch"):
            executor.run_jobs([job("wrong")], policy=SweetStrengthPolicy(4),
                              policy_sha256="0" * 64)
    finally:
        executor.close()


def test_incorrect_worker_policy_hash_cannot_be_committed():
    executor = pool({"bad_policy_hash": True}, timeout=1)
    try:
        with pytest.raises(RuntimeError, match="invalid worker result"):
            executor.run_jobs([job("wrong")])
        assert executor.report()["worker_failures"]
    finally:
        executor.close()
