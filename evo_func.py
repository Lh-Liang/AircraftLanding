def solve(**kwargs):
    num_planes = kwargs["num_planes"]
    num_runways = kwargs["num_runways"]
    planes = kwargs["planes"]
    separation = kwargs["separation"]

    indices = list(range(num_planes))

    def penalty(plane, t):
        target = plane["target"]
        if t < target:
            return (target - t) * plane["penalty_early"]
        if t > target:
            return (t - target) * plane["penalty_late"]
        return 0.0

    def lower_bound_on_runway(plane_idx, runway_history):
        """Earliest feasible landing time for plane_idx given a runway history.

        runway_history is a list of (prev_plane_idx, prev_landing_time).
        """
        lb = planes[plane_idx]["earliest"]
        if not runway_history:
            return lb
        # Max over all previous aircraft on that runway.
        for prev_idx, prev_time in runway_history:
            req = prev_time + separation[prev_idx][plane_idx]
            if req > lb:
                lb = req
        return lb

    def local_repair_times(runway_histories, schedule, max_iter=3):
        """Cheap local improvement: re-optimize landing times on each runway.

        Keeps the assigned runway order fixed, but adjusts each aircraft's
        landing time within its feasible window to reduce penalty.
        """

        # Extract runway sequences in scheduled order.
        runway_seqs = [[pi for (pi, _) in hist] for hist in runway_histories]

        # Initialize times from current schedule.
        times = {pi: float(schedule[pi + 1]["landing_time"]) for pi in schedule}

        def recompute_min_max(seq):
            k = len(seq)
            min_t = [0.0] * k
            max_t = [0.0] * k

            # Forward: earliest-feasible times.
            for idx, p in enumerate(seq):
                e = float(planes[p]["earliest"])
                if idx == 0:
                    min_t[idx] = e
                else:
                    prev = seq[idx - 1]
                    min_t[idx] = max(e, min_t[idx - 1] + float(separation[prev][p]))

            # Backward: latest-feasible times.
            for ridx in range(k - 1, -1, -1):
                p = seq[ridx]
                l = float(planes[p]["latest"])
                if ridx == k - 1:
                    max_t[ridx] = l
                else:
                    nxt = seq[ridx + 1]
                    max_t[ridx] = min(l, max_t[ridx + 1] - float(separation[p][nxt]))

            return min_t, max_t

        for _ in range(max_iter):
            changed = False
            for seq in runway_seqs:
                if len(seq) <= 1:
                    continue

                min_t, max_t = recompute_min_max(seq)
                if any(min_t[i] > max_t[i] for i in range(len(seq))):
                    continue

                # Forward choose best times given predecessor constraints.
                for i, p in enumerate(seq):
                    target = float(planes[p]["target"])
                    if i == 0:
                        L = min_t[i]
                    else:
                        prev = seq[i - 1]
                        L = max(min_t[i], times[prev] + float(separation[prev][p]))
                    U = max_t[i]
                    if L > U:
                        L, U = min_t[i], max_t[i]
                    new_t = max(L, min(target, U))
                    if abs(new_t - times[p]) > 1e-9:
                        changed = True
                        times[p] = new_t

                # Backward tighten to respect successor constraints.
                for i in range(len(seq) - 2, -1, -1):
                    p = seq[i]
                    nxt = seq[i + 1]
                    U = times[nxt] - float(separation[p][nxt])
                    if times[p] > U:
                        new_t = max(min_t[i], min(U, max_t[i]))
                        if abs(new_t - times[p]) > 1e-9:
                            changed = True
                            times[p] = new_t

            if not changed:
                break

        # Write back repaired times.
        for r, seq in enumerate(runway_seqs):
            new_hist = []
            for p in seq:
                t = times[p]
                schedule[p + 1]["landing_time"] = t
                new_hist.append((p, t))
            runway_histories[r] = new_hist

        return schedule

    def local_repair_times(runway_histories, schedule, max_iter=2):
        """Cheap local repair/improvement.

        Keep the current runway assignment + aircraft order on each runway, and
        adjust landing times within feasibility windows to reduce penalties.

        Runs in O(total_planes * max_iter) with simple forward/backward passes.
        """

        runway_seqs = [[pi for (pi, _) in hist] for hist in runway_histories]
        times = {pi: float(schedule[pi + 1]["landing_time"]) for pi in schedule}

        def recompute_bounds(seq):
            k = len(seq)
            min_t = [0.0] * k
            max_t = [0.0] * k

            for i, p in enumerate(seq):
                e = float(planes[p]["earliest"])
                if i == 0:
                    min_t[i] = e
                else:
                    prev = seq[i - 1]
                    min_t[i] = max(e, min_t[i - 1] + float(separation[prev][p]))

            for i in range(k - 1, -1, -1):
                p = seq[i]
                l = float(planes[p]["latest"])
                if i == k - 1:
                    max_t[i] = l
                else:
                    nxt = seq[i + 1]
                    max_t[i] = min(l, max_t[i + 1] - float(separation[p][nxt]))

            return min_t, max_t

        for _ in range(max_iter):
            changed = False
            for seq in runway_seqs:
                if len(seq) <= 1:
                    continue

                min_t, max_t = recompute_bounds(seq)
                if any(min_t[i] > max_t[i] for i in range(len(seq))):
                    continue

                # Forward: choose best times given predecessors.
                for i, p in enumerate(seq):
                    target = float(planes[p]["target"])
                    if i == 0:
                        L = min_t[i]
                    else:
                        prev = seq[i - 1]
                        L = max(min_t[i], times[prev] + float(separation[prev][p]))
                    U = max_t[i]
                    if L > U:
                        continue
                    new_t = max(L, min(target, U))
                    if abs(new_t - times[p]) > 1e-9:
                        times[p] = new_t
                        changed = True

                # Backward: enforce successor separations.
                for i in range(len(seq) - 2, -1, -1):
                    p = seq[i]
                    nxt = seq[i + 1]
                    U = times[nxt] - float(separation[p][nxt])
                    if times[p] > U:
                        L = min_t[i]
                        UU = max_t[i]
                        new_t = max(L, min(U, UU))
                        if abs(new_t - times[p]) > 1e-9:
                            times[p] = new_t
                            changed = True

            if not changed:
                break

        # Write back repaired times (and keep histories consistent).
        for r, seq in enumerate(runway_seqs):
            new_hist = []
            for p in seq:
                t = float(times[p])
                schedule[p + 1]["landing_time"] = t
                new_hist.append((p, t))
            runway_histories[r] = new_hist

        return schedule

    def try_build(order_mode="latest", runway_mode="min_lb", landing_mode="lb"):
        if order_mode == "latest":
            order = sorted(
                indices,
                key=lambda i: (
                    planes[i]["latest"],
                    planes[i]["target"],
                    planes[i]["earliest"],
                ),
            )
        elif order_mode == "target":
            order = sorted(
                indices,
                key=lambda i: (
                    planes[i]["target"],
                    planes[i]["latest"],
                    planes[i]["earliest"],
                ),
            )
        elif order_mode == "slack":
            order = sorted(
                indices,
                key=lambda i: (
                    planes[i]["latest"] - planes[i]["earliest"],
                    planes[i]["latest"],
                    planes[i]["target"],
                ),
            )
        else:
            order = sorted(
                indices,
                key=lambda i: (
                    planes[i]["earliest"],
                    planes[i]["latest"],
                    planes[i]["target"],
                ),
            )

        runway_histories = [[] for _ in range(num_runways)]
        schedule = {}

        for plane_idx in order:
            plane = planes[plane_idx]
            latest = plane["latest"]
            target = plane["target"]
            candidates = []

            for r in range(num_runways):
                lb = lower_bound_on_runway(plane_idx, runway_histories[r])
                if lb > latest:
                    continue

                # Best achievable per-plane penalty on this runway occurs at
                # t* = clip(target, [lb, latest]) for the piecewise-linear cost.
                t_star = max(lb, min(target, latest))
                pen_star = penalty(plane, t_star)

                if landing_mode == "target_clip":
                    t = t_star
                elif landing_mode == "best_in_window":
                    # Choose a landing time within [lb, latest] that minimizes
                    # per-plane penalty. For a piecewise-linear penalty, an
                    # optimum is always at {lb, clip(target), latest}.
                    time_options = {lb, t_star, latest}
                    # Prefer earlier times on ties: earlier arrivals loosen
                    # subsequent lower bounds on this runway.
                    t = min(time_options, key=lambda tt: (penalty(plane, tt), tt))
                elif landing_mode == "target_neighborhood":
                    # Start from clipped target, then probe a small neighborhood
                    # within [lb, latest] to improve penalty when costs are
                    # asymmetric. Tie-break: closer to target, then earlier.
                    t0 = t_star
                    span = max(0.0, latest - lb)
                    step = max(1.0, span / 10.0)

                    probe = [t0, t0 - step, t0 + step, t0 - 2 * step, t0 + 2 * step, lb, latest]
                    best = None
                    seen = set()
                    for tt in probe:
                        if tt < lb:
                            tt = lb
                        elif tt > latest:
                            tt = latest
                        key = round(float(tt), 9)
                        if key in seen:
                            continue
                        seen.add(key)
                        pen = penalty(plane, tt)
                        dist = abs(tt - target)
                        cand = (pen, dist, tt)
                        if best is None or cand < best:
                            best = cand
                    t = best[2] if best is not None else lb
                else:
                    t = lb

                slack = latest - lb  # remaining feasible window width on this runway
                # Store both actual penalty at chosen t and the best-achievable
                # penalty on this runway (at t_star) for runway comparisons.
                # Candidate tuple includes the runway, chosen landing time, and
                # some helper values used for runway comparisons.
                candidates.append((r, t, lb, slack, penalty(plane, t), pen_star))

            if not candidates:
                return None

            if runway_mode == "min_penalty":
                # minimize (penalty, lb)
                candidates.sort(key=lambda x: (x[4], x[2], x[0]))
            elif runway_mode == "min_penalty_then_slack":
                # Compare runways by best achievable penalty at t* = clip(target).
                # Among ties prefer more slack (latest - lb), then smaller lb.
                candidates.sort(key=lambda x: (x[5], -x[3], x[2], x[0]))
            elif runway_mode == "true_cost":
                # "True" cost proxy: prioritize best achievable penalty (at t*)
                # but add a tiny preference for earlier actual landing times.
                candidates.sort(key=lambda x: (x[5] + 0.001 * x[1], x[2], -x[3], x[0]))
            elif runway_mode == "max_slack":
                # choose the runway that leaves the most slack after respecting
                # separation. Break ties with smaller lb then smaller penalty.
                candidates.sort(key=lambda x: (-x[3], x[2], x[4], x[0]))
            else:
                # minimize (lb, penalty)
                candidates.sort(key=lambda x: (x[2], x[4], x[0]))

            best_r, best_t, _, _, _, _ = candidates[0]

            # Maintain sorted runway timeline (insertion) to keep histories
            # ordered by time even if best_t is not monotone.
            hist = runway_histories[best_r]
            if not hist or best_t >= hist[-1][1]:
                hist.append((plane_idx, best_t))
            else:
                lo, hi = 0, len(hist)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if hist[mid][1] <= best_t:
                        lo = mid + 1
                    else:
                        hi = mid
                hist.insert(lo, (plane_idx, best_t))

            schedule[plane_idx + 1] = {"landing_time": best_t, "runway": best_r + 1}

        return schedule

    attempts = [
        ("latest", "min_lb", "lb"),
        ("slack", "min_lb", "lb"),
        ("target", "min_lb", "lb"),
        # Runway selection with a slightly more global-ish cost proxy.
        ("target", "true_cost", "best_in_window"),
        # Runway selection based on best per-plane landing time t* (not just lb).
        ("target", "min_penalty_then_slack", "best_in_window"),
        ("target", "min_penalty", "target_clip"),
        ("target", "min_penalty", "best_in_window"),
        ("target", "min_penalty", "target_neighborhood"),
        ("earliest", "min_lb", "lb"),
    ]

    best_schedule = None
    best_total_penalty = None

    for order_mode, runway_mode, landing_mode in attempts:
        schedule = try_build(
            order_mode=order_mode,
            runway_mode=runway_mode,
            landing_mode=landing_mode,
        )
        if schedule is None or len(schedule) != num_planes:
            continue

        # Choose the best schedule by total penalty (lower is better).
        total_pen = 0.0
        for i in range(1, num_planes + 1):
            t = schedule[i]["landing_time"]
            total_pen += penalty(planes[i - 1], t)

        if best_total_penalty is None or total_pen < best_total_penalty:
            best_total_penalty = total_pen
            best_schedule = schedule

    if best_schedule is not None:
        return {"schedule": best_schedule}

    fallback = {}
    for i, plane in enumerate(planes, start=1):
        fallback[i] = {"landing_time": plane["target"], "runway": 1}

    return {"schedule": fallback}
