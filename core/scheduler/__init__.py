"""NCCL C²-AFCL accounting. Acceptances and server steps have different clocks."""

from bisect import bisect_right
from collections import Counter


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_events(events, cfg, coverage, final_version):
    clients, tasks = cfg["client_num_in_total"], cfg["num_tasks"]
    k = cfg["buffer_size"]
    require(k > 0 and clients > 0 and tasks > 0, "Invalid dimensions")
    arrivals = coverage["task_arrival"]
    require(
        len(arrivals) == clients
        and all(
            len(a) == tasks and a[0] == 0 and all(x < y for x, y in zip(a, a[1:]))
            for a in arrivals
        ),
        "Arrival schedule",
    )
    seen = set()
    previous = (-1, -1)
    free = [0] * clients
    dispatched = [[0] * tasks for _ in range(clients)]
    accepted = [[0] * tasks for _ in range(clients)]
    pending = Counter()
    version = 0
    replay = 0
    update_rounds = []
    for e in events:
        i, t, j = e["client"], e["task"], e["job_id"]
        send, receive = e["dispatch_round"], e["round"]
        require(
            0 <= i < clients and 0 <= t < tasks and j >= 0 and j not in seen,
            "Invalid or duplicate job",
        )
        require((receive, j) > previous, "Events out of order")
        previous = (receive, j)
        seen.add(j)
        require(
            free[i] <= send < receive <= send + cfg["max_delay"],
            "Invalid client timing",
        )
        free[i] = receive
        require(
            arrivals[i][t] == e["task_arrival_round"]
            and t == bisect_right(arrivals[i], send) - 1,
            "Wrong active task",
        )
        require(
            e["base_version"] == bisect_right(update_rounds, send), "Wrong pull version"
        )
        stale = version - e["base_version"]
        require(
            e["arrival_version"] == version and e["staleness"] == stale,
            "Stale-version mismatch",
        )
        require(e["accepted"] is (stale <= cfg["max_staleness"]), "Admission mismatch")
        dispatched[i][t] += 1
        require(
            0 <= e["replay_samples"] <= cfg["memory_size"] and e["current_samples"] > 0,
            "Sample counts",
        )
        replay += e["replay_samples"]
        if e["accepted"]:
            accepted[i][t] += 1
            pending[t] += 1
        flush = pending[t] == k
        require(e["aggregated"] is flush, "Task buffer trigger mismatch")
        if flush:
            version += 1
            update_rounds.append(receive)
            pending[t] = 0
        require(e["version"] == version, "Server version mismatch")
    require(seen == set(range(len(events))), "Missing jobs")
    require(
        dispatched == coverage["dispatch_counts"]
        and accepted == coverage["accepted_counts"],
        "Inconsistent coverage",
    )
    # The final drain runs AFTER the last logged arrival. Reconcile it with metrics.csv.
    partial = {str(t): pending[t] for t in sorted(pending) if pending[t]}
    require(version + len(partial) == final_version, "End-of-run buffer accounting")
    hits = sum(map(sum, accepted))
    require(hits == k * version + sum(partial.values()), "Lost accepted update")
    return dict(
        dispatched=len(events),
        accepted=hits,
        rejected=len(events) - hits,
        pairs=clients * tasks,
        covered_pairs=sum(x > 0 for row in dispatched for x in row),
        accepted_pairs=sum(x > 0 for row in accepted for x in row),
        replay_examples_scheduled=replay,
        full_steps=version,
        final_partial_buffers=partial,
        final_version=final_version,
    )
