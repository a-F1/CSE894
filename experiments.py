import numpy as np
import time
import json
from scipy.spatial.distance import cdist
import pulp


def generate_instance(n_fac, n_cli, cost_regime="medium", seed=None):
    rng = np.random.RandomState(seed)
    fac_locs = rng.uniform(0, 100, size=(n_fac, 2))
    cli_locs = rng.uniform(0, 100, size=(n_cli, 2))
    c = cdist(fac_locs, cli_locs)

    regimes = {
        "low":    (10, 50),
        "medium": (50, 200),
        "high":   (200, 500),
    }
    lo, hi = regimes[cost_regime]
    f = rng.uniform(lo, hi, size=n_fac)
    return f, c


def lp_lower_bound(f, c):
    n_fac, n_cli = c.shape
    prob = pulp.LpProblem("UFLP_LP", pulp.LpMinimize)

    y = [pulp.LpVariable(f"y_{i}", 0, 1) for i in range(n_fac)]
    x = [[pulp.LpVariable(f"x_{i}_{j}", 0, 1) for j in range(n_cli)]
         for i in range(n_fac)]

    prob += (pulp.lpSum(f[i] * y[i] for i in range(n_fac))
             + pulp.lpSum(c[i][j] * x[i][j]
                          for i in range(n_fac) for j in range(n_cli)))

    for j in range(n_cli):
        prob += pulp.lpSum(x[i][j] for i in range(n_fac)) == 1
    for i in range(n_fac):
        for j in range(n_cli):
            prob += x[i][j] <= y[i]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(prob.objective)


def primal_dual(f, c):
    n_fac, n_cli = c.shape
    v = np.zeros(n_cli)
    w = np.zeros((n_fac, n_cli))

    connected = np.zeros(n_cli, dtype=bool)
    T = set()

    while not connected.all():
        unconnected = np.where(~connected)[0]

        min_delta = np.inf
        event_type = None
        event_data = None

        for j in unconnected:
            for i in T:
                if v[j] < c[i][j]:
                    delta = c[i][j] - v[j]
                    if delta < min_delta:
                        min_delta = delta
                        event_type = "connect"
                        event_data = (j, i)

            for i in range(n_fac):
                if i in T:
                    continue
                current_w = sum(max(0, v[jj] - c[i][jj]) for jj in range(n_cli)
                                if not connected[jj])
                current_w += sum(max(0, v[jj] - c[i][jj]) for jj in range(n_cli)
                                if connected[jj])
                slack = f[i] - current_w
                if slack <= 1e-12:
                    if 0 < min_delta:
                        min_delta = 0
                        event_type = "tight"
                        event_data = i
                    continue

                n_contributing = 0
                for jj in unconnected:
                    if v[jj] >= c[i][jj] - 1e-12:
                        n_contributing += 1

                gaps = []
                for jj in unconnected:
                    gaps.append(max(0, c[i][jj] - v[jj]))
                gaps.sort()
                remaining_slack = slack
                delta_i = np.inf
                active = 0
                prev_gap = 0
                for gap in gaps:
                    incr = gap - prev_gap
                    if active * incr >= remaining_slack:
                        delta_i = prev_gap + remaining_slack / active
                        break
                    remaining_slack -= active * incr
                    prev_gap = gap
                    active += 1
                else:
                    if active > 0:
                        delta_i = prev_gap + remaining_slack / active

                if delta_i < min_delta:
                    min_delta = delta_i
                    event_type = "tight"
                    event_data = i

        if min_delta == np.inf:
            break

        for j in unconnected:
            v[j] += min_delta

        for i in range(n_fac):
            for j in range(n_cli):
                w[i][j] = max(0, v[j] - c[i][j])

        if event_type == "connect":
            j, i = event_data
            connected[j] = True
        elif event_type == "tight":
            i = event_data
            T.add(i)
            for j in range(n_cli):
                if not connected[j] and v[j] >= c[i][j] - 1e-9:
                    connected[j] = True

    T_list = list(T)
    T_prime = []
    removed = set()
    for i in T_list:
        if i in removed:
            continue
        T_prime.append(i)
        for h in T_list:
            if h == i or h in removed:
                continue
            for j in range(n_cli):
                if w[i][j] > 1e-12 and w[h][j] > 1e-12:
                    removed.add(h)
                    break

    if not T_prime:
        T_prime = [np.argmin(f)]

    open_set = np.array(T_prime)
    assignment_costs = c[open_set]
    assignments = open_set[np.argmin(assignment_costs, axis=0)]
    total_cost = sum(f[i] for i in T_prime) + sum(c[assignments[j], j] for j in range(n_cli))
    return total_cost, set(T_prime)


def local_search(f, c, epsilon=0.05, max_iter=5000):
    n_fac, n_cli = c.shape

    def cost(S_list):
        if not S_list:
            return np.inf
        S_arr = np.array(S_list)
        fac_cost = sum(f[i] for i in S_list)
        assign_cost = np.min(c[S_arr], axis=0).sum()
        return fac_cost + assign_cost

    best_single = min(range(n_fac), key=lambda i: f[i] + c[i].sum())
    S = {best_single}
    current_cost = cost(list(S))

    delta_threshold = epsilon * current_cost / (4 * n_fac) if n_fac > 0 else 0

    for iteration in range(max_iter):
        improved = False

        best_new_cost = current_cost
        best_move = None
        for i in range(n_fac):
            if i in S:
                continue
            new_S = list(S | {i})
            nc = cost(new_S)
            if nc < best_new_cost - delta_threshold:
                best_new_cost = nc
                best_move = ("add", i)

        if len(S) > 1:
            for i in list(S):
                new_S = list(S - {i})
                nc = cost(new_S)
                if nc < best_new_cost - delta_threshold:
                    best_new_cost = nc
                    best_move = ("drop", i)

        for i_out in list(S):
            for i_in in range(n_fac):
                if i_in in S:
                    continue
                new_S = list((S - {i_out}) | {i_in})
                nc = cost(new_S)
                if nc < best_new_cost - delta_threshold:
                    best_new_cost = nc
                    best_move = ("swap", i_out, i_in)

        if best_move is None:
            break

        if best_move[0] == "add":
            S.add(best_move[1])
        elif best_move[0] == "drop":
            S.discard(best_move[1])
        elif best_move[0] == "swap":
            S.discard(best_move[1])
            S.add(best_move[2])

        current_cost = best_new_cost
        delta_threshold = epsilon * current_cost / (4 * n_fac) if n_fac > 0 else 0

    return current_cost, S


def greedy(f, c):
    n_fac, n_cli = c.shape
    S = set(range(n_cli))
    X = set()
    f_remaining = f.copy()
    assignment = np.full(n_cli, -1, dtype=int)
    c_current = np.full(n_cli, np.inf)

    while S:
        best_ratio = np.inf
        best_fac = None
        best_clients = None

        for i in range(n_fac):
            savings = 0.0
            for j in range(n_cli):
                if j not in S and c_current[j] > c[i][j]:
                    savings += c_current[j] - c[i][j]

            unconnected = list(S)
            dists = [(c[i][j], j) for j in unconnected]
            dists.sort()

            cumulative = f_remaining[i] - savings
            for k, (d, j) in enumerate(dists):
                cumulative += d
                ratio = cumulative / (k + 1)
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_fac = i
                    best_clients = [jj for _, jj in dists[:k+1]]

        if best_fac is None:
            break

        X.add(best_fac)
        f_remaining[best_fac] = 0.0

        for j in best_clients:
            S.discard(j)
            assignment[j] = best_fac
            c_current[j] = c[best_fac][j]

        for j in range(n_cli):
            if j not in S and c[best_fac][j] < c_current[j]:
                assignment[j] = best_fac
                c_current[j] = c[best_fac][j]

    total_cost = sum(f[i] for i in X) + c_current.sum()
    return total_cost, X


def run_experiments():
    configs = [
        (10, 20, "low"),
        (10, 20, "medium"),
        (10, 20, "high"),
        (20, 40, "low"),
        (20, 40, "medium"),
        (20, 40, "high"),
        (30, 60, "low"),
        (30, 60, "medium"),
        (30, 60, "high"),
        (50, 100, "low"),
        (50, 100, "medium"),
        (50, 100, "high"),
    ]

    n_trials = 10
    results = []

    for n_fac, n_cli, regime in configs:
        print(f"\n=== |F|={n_fac}, |D|={n_cli}, regime={regime} ===")
        pd_ratios, ls_ratios, gr_ratios = [], [], []
        pd_times, ls_times, gr_times = [], [], []

        for trial in range(n_trials):
            seed = trial * 1000 + n_fac * 100 + n_cli
            f_costs, c_costs = generate_instance(n_fac, n_cli, regime, seed)

            lb = lp_lower_bound(f_costs, c_costs)
            if lb < 1e-6:
                continue

            t0 = time.time()
            pd_cost, _ = primal_dual(f_costs, c_costs)
            pd_time = time.time() - t0
            pd_ratios.append(pd_cost / lb)
            pd_times.append(pd_time)

            t0 = time.time()
            ls_cost, _ = local_search(f_costs, c_costs)
            ls_time = time.time() - t0
            ls_ratios.append(ls_cost / lb)
            ls_times.append(ls_time)

            t0 = time.time()
            gr_cost, _ = greedy(f_costs, c_costs)
            gr_time = time.time() - t0
            gr_ratios.append(gr_cost / lb)
            gr_times.append(gr_time)

            print(f"  trial {trial}: LP={lb:.1f}  PD={pd_cost:.1f}({pd_cost/lb:.3f})  "
                  f"LS={ls_cost:.1f}({ls_cost/lb:.3f})  GR={gr_cost:.1f}({gr_cost/lb:.3f})")

        row = {
            "n_fac": n_fac, "n_cli": n_cli, "regime": regime,
            "pd_ratio_mean": np.mean(pd_ratios), "pd_ratio_std": np.std(pd_ratios),
            "ls_ratio_mean": np.mean(ls_ratios), "ls_ratio_std": np.std(ls_ratios),
            "gr_ratio_mean": np.mean(gr_ratios), "gr_ratio_std": np.std(gr_ratios),
            "pd_time_mean": np.mean(pd_times),
            "ls_time_mean": np.mean(ls_times),
            "gr_time_mean": np.mean(gr_times),
        }
        results.append(row)
        print(f"  AVG RATIO  PD={row['pd_ratio_mean']:.3f}  "
              f"LS={row['ls_ratio_mean']:.3f}  GR={row['gr_ratio_mean']:.3f}")
        print(f"  AVG TIME   PD={row['pd_time_mean']:.4f}s  "
              f"LS={row['ls_time_mean']:.4f}s  GR={row['gr_time_mean']:.4f}s")

    print("\n\n=== SCALABILITY (medium cost) ===")
    scale_configs = [
        (10, 20), (20, 40), (30, 60), (50, 100), (75, 150),
    ]
    scale_results = []
    for n_fac, n_cli in scale_configs:
        print(f"\n--- |F|={n_fac}, |D|={n_cli} ---")
        pd_ts, ls_ts, gr_ts = [], [], []
        for trial in range(5):
            seed = 9999 + trial * 100 + n_fac
            f_costs, c_costs = generate_instance(n_fac, n_cli, "medium", seed)

            t0 = time.time(); primal_dual(f_costs, c_costs); pd_ts.append(time.time()-t0)
            t0 = time.time(); local_search(f_costs, c_costs); ls_ts.append(time.time()-t0)
            t0 = time.time(); greedy(f_costs, c_costs); gr_ts.append(time.time()-t0)

        sr = {"n_fac": n_fac, "n_cli": n_cli,
              "pd_time": np.mean(pd_ts), "ls_time": np.mean(ls_ts), "gr_time": np.mean(gr_ts)}
        scale_results.append(sr)
        print(f"  PD={sr['pd_time']:.4f}s  LS={sr['ls_time']:.4f}s  GR={sr['gr_time']:.4f}s")

    with open("results.json", "w") as fp:
        json.dump({"approx": results, "scale": scale_results}, fp, indent=2)
    print("\nResults saved to results.json")

    generate_plots(results, scale_results)


def generate_plots(results, scale_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, size_label, nf, nc in zip(axes,
            [r"$|F|=10,\;|D|=20$", r"$|F|=20,\;|D|=40$", r"$|F|=50,\;|D|=100$"],
            [10, 20, 50], [20, 40, 100]):
        rows = [r for r in results if r["n_fac"] == nf and r["n_cli"] == nc]
        regimes = [r["regime"] for r in rows]
        pd_vals = [r["pd_ratio_mean"] for r in rows]
        ls_vals = [r["ls_ratio_mean"] for r in rows]
        gr_vals = [r["gr_ratio_mean"] for r in rows]

        x = np.arange(len(regimes))
        w = 0.25
        ax.bar(x - w, pd_vals, w, label="Primal-Dual", color="#4C72B0", edgecolor="black", linewidth=0.5)
        ax.bar(x, ls_vals, w, label="Local Search", color="#55A868", edgecolor="black", linewidth=0.5)
        ax.bar(x + w, gr_vals, w, label="Greedy", color="#C44E52", edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([r.capitalize() for r in regimes])
        ax.set_title(size_label, fontsize=11)
        ax.set_xlabel("Facility Cost Regime")
        ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Empirical Approximation Ratio")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_approx_ratio.pdf", bbox_inches="tight")
    print("Saved fig_approx_ratio.pdf")

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    sizes = [r["n_fac"] + r["n_cli"] for r in scale_results]
    labels = [f"{r['n_fac']}+{r['n_cli']}" for r in scale_results]
    ax2.plot(sizes, [r["pd_time"] for r in scale_results], "o-",
             label="Primal-Dual", color="#4C72B0", linewidth=2, markersize=6)
    ax2.plot(sizes, [r["ls_time"] for r in scale_results], "s-",
             label="Local Search", color="#55A868", linewidth=2, markersize=6)
    ax2.plot(sizes, [r["gr_time"] for r in scale_results], "^-",
             label="Greedy", color="#C44E52", linewidth=2, markersize=6)
    ax2.set_xlabel(r"Problem Size ($|F| + |D|$)")
    ax2.set_ylabel("Running Time (seconds)")
    ax2.set_title("Scalability Comparison (Medium Cost Regime)")
    ax2.set_yscale("log")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("fig_scalability.pdf", bbox_inches="tight")
    print("Saved fig_scalability.pdf")

    plt.close("all")


if __name__ == "__main__":
    run_experiments()
