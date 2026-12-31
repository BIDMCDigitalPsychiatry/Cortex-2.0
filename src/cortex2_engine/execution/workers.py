"""Tasks in worker processes inside one shared memory limit.

:func:`run_in_workers` starts one process per task, admits a task only when its
grant fits beside the parent and the grants already out, watches the whole
process tree and passes failures on. What a task is, what it needs and what its
failure looks like come from the caller.

A *grant* is the most memory one worker and its children may use. It is a part
of the one limit, never a limit of its own beside it. A grant is an estimate: a
worker that is refused a step, or is measured above its grant while the whole
still fits the limit, runs once more alone. A worker measured above what the
limit leaves it ends the run, as does the process tree above the limit. So does
a failed measurement, in the parent or in any worker.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from multiprocessing.connection import wait
from typing import Any

from cortex2_engine.execution.memory import (
    MIB,
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
    tree_rss_bytes,
)

#: Kept free for the parent while workers run.
PARENT_RESERVE_BYTES = 64 * MIB


class WorkerStoppedError(RuntimeError):
    """A worker process ended without an answer."""


def run_in_workers(
    tasks: list[str],
    *,
    target: Callable[[Any, dict], None],
    job: Callable[[str], dict],
    need: Callable[[str], int],
    guard: MemoryGuard,
    workers: int,
    smallest_grant: int,
    done: list[dict],
    failed: Callable[[str, Exception, str | None], dict],
    was_refused: Callable[[dict], bool],
    join_tries: Callable[[dict, dict], None],
    tree_bytes: Callable[[int], int] = tree_rss_bytes,
    reserve_bytes: int = PARENT_RESERVE_BYTES,
) -> dict[str, int]:
    """Runs tasks in worker processes, each once or, if refused, twice.

    Args:
        tasks: Task ids, in the order their answers are wanted.
        target: Module-level function ``target(connection, job)`` of a worker.
            It sends one dictionary with ``peak_tree`` (the most memory its own
            tree had), ``breach`` (its guard's breach or None), ``failure``
            (its guard's failed measurement or None) and whatever else the
            caller needs, then closes the connection.
        job: The job of a task, without its ``grant``, which is added here.
        need: Estimated memory of a task's worker. A task that needs more than
            the limit runs alone with all that is left, and stops itself
            before a step that does not fit.
        guard: The run's one guard. The parent and all workers count.
        workers: Most processes at once.
        smallest_grant: Below this much room no worker is started.
        done: Receives the answers in the order of ``tasks`` on every way out.
        failed: The answer of a task that gave none: id, error, stop reason.
        was_refused: Whether an answer says that a step was refused.
        join_tries: ``join_tries(second, first)`` adds what the first try did
            to the answer of the second.
        tree_bytes: Resident memory of a process and its children.
        reserve_bytes: Kept free for the parent.

    Returns:
        Facts about the scheduling.

    Raises:
        MemoryBreachError: The limit was passed. Every worker was stopped.
        MemoryMeasurementError: The parent or a worker could not measure its
            processes. Every worker was stopped.
    """
    context = multiprocessing.get_context("spawn")
    needed = {i: need(i) for i in tasks}
    waiting, alone = list(tasks), []
    running: dict[Any, dict] = {}
    results: dict[str, dict] = {}
    facts = {"max_workers_at_once": 0, "n_waits_for_memory": 0, "n_rerun_alone": 0}

    def worker_bytes(process) -> int:
        """Memory of a worker and its children; nothing once it has ended."""
        if not process.is_alive():
            return 0
        try:
            return tree_bytes(process.pid)
        except MemoryMeasurementError as error:
            # It may have ended meanwhile. Only the system's word for that counts.
            process.join(timeout=1)
            if process.is_alive():
                guard.record_failure(type(error).__name__)
                raise
            return 0

    def parent_bytes() -> int:
        """The parent on its own."""
        return guard.sample() - sum(
            worker_bytes(j["process"]) for j in running.values()
        )

    def available() -> int:
        """Room for grants: the limit less the parent on its own."""
        return (
            guard.limit_bytes
            - parent_bytes()
            - reserve_bytes
            - sum(j["grant"] for j in running.values())
        )

    def start(task: str, grant: int, whole: bool) -> None:
        guard.check("starting a worker")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=target,
            args=(sender, {**job(task), "grant": int(grant)}),
            daemon=True,
        )
        process.start()
        sender.close()
        running[receiver] = {
            "id": task,
            "process": process,
            "grant": int(grant),
            "whole": whole,
        }
        facts["max_workers_at_once"] = max(facts["max_workers_at_once"], len(running))

    try:
        while waiting or alone or running:
            while waiting and len(running) < workers:
                room = available()
                if needed[waiting[0]] <= room:
                    task = waiting.pop(0)
                    start(task, needed[task], False)
                elif running:
                    facts["n_waits_for_memory"] += 1
                    break
                else:
                    alone.append(waiting.pop(0))
                    break
            if alone and not running:
                room, task = available(), alone.pop(0)
                if room < smallest_grant:
                    guard.stop_reason = "starting a worker"
                    error = MemoryBudgetError(
                        "No worker can start inside the memory limit of "
                        f"{guard.limit_bytes / MIB:.0f} MiB."
                    )
                    results[task] = failed(task, error, guard.stop_reason)
                    continue
                start(task, room, True)
            for receiver in wait(list(running), timeout=PeakSampler.INTERVAL_S):
                ended = running.pop(receiver)
                try:
                    answer = receiver.recv()
                except EOFError:
                    answer = None
                receiver.close()
                ended["process"].join()
                if answer is None:
                    results[ended["id"]] = failed(
                        ended["id"], WorkerStoppedError("worker"), None
                    )
                    continue
                before = results.get(ended["id"])
                if before is not None:
                    join_tries(answer, before)
                results[ended["id"]] = answer
                peak, breach = answer["peak_tree"], answer["breach"]
                failure = answer.get("failure")
                if failure is not None:
                    guard.record_failure(failure.error_type, stage=failure.stage)
                    break
                ends_run = breach is not None and (
                    ended["whole"] or peak + parent_bytes() > guard.limit_bytes
                )
                if ends_run:
                    guard.record(
                        breach.measured_bytes,
                        limit_bytes=breach.limit_bytes,
                        stage=breach.stage,
                    )
                guard.record(peak)
                if ends_run:
                    break
                if (breach is not None or was_refused(answer)) and not ended["whole"]:
                    # The estimate was too low: once more, with all the room.
                    facts["n_rerun_alone"] += 1
                    alone.append(ended["id"])
            guard.check("running workers")
    finally:
        done.extend(results[i] for i in tasks if i in results)
        for left in running.values():
            left["process"].terminate()
        for left in running.values():
            left["process"].join()
    return facts
