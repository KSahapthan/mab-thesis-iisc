import numpy as np
import matplotlib.pyplot as plt

# generates a single oblivious adversarial instance with specified parameters (n,k) and regime type + seed
def generate_adversarial_instance(
    n=100000,
    k=10,
    regime_type="switching",
    seed=42,
    num_segments=4
):
    """
    Generate an oblivious adversarial MAB instance.

    Parameters
    ----------
    n : int
        Horizon
    k : int
        Number of arms
    regime_type : str
        Type of reward structure
    seed : int
        Random seed
    num_segments : int
        Number of segments (for switching regime)

    Returns
    -------
    rewards : np.ndarray (n, k)
    costs : np.ndarray (k,)
    """

    rng = np.random.default_rng(seed)

    # initialize reward matrix
    rewards = np.zeros((n, k))

    if regime_type == "switching":
        segment_length = n // num_segments
        for s in range(num_segments):
            start = s * segment_length
            end = (s + 1) * segment_length if s < num_segments - 1 else n
            best_arm = rng.integers(k)
            # base rewards
            rewards[start:end] = rng.uniform(0.1, 0.5, size=(end - start, k))
            # boost best arm in this segment
            rewards[start:end, best_arm] = rng.uniform(0.7, 1.0, size=(end - start))

    elif regime_type == "noisy_best":
        rewards = rng.uniform(0.3, 0.6, size=(n, k))
        best_arm = rng.integers(k)
        rewards[:, best_arm] = rng.uniform(0.7, 0.9, size=n)

    elif regime_type == "near_tie":
        base = rng.uniform(0.5, 0.7)
        # fixed API
        noise = rng.normal(0.0, 1.0, size=(n, k))  
        rewards = base + 0.05 * noise
        rewards = np.clip(rewards, 0.0, 1.0)

    else:
        rewards = rng.random((n, k))

    # generate costs
    costs = rng.uniform(0.1, 1.0, size=k)

    return rewards, costs

# simulate a single run of EXP3 on a given instance and return regret trajectories
def simulate_exp3(
    rewards,
    costs,
    alpha,
    eta=None,
    seed=42
):
    """
    Simulate naive EXP3 on a reward matrix.

    Parameters
    ----------
    rewards : np.ndarray (n, k)
        Reward matrix
    costs : np.ndarray (k,)
        Cost vector
    alpha : float
        Subsidy parameter
    eta : float, optional
        Learning rate (default: sqrt(log k / (k n)))
    seed : int
        Random seed
    """

    rng = np.random.default_rng(seed)

    n, k = rewards.shape

    # learning rate
    if eta is None:
        eta = np.sqrt(np.log(k) / (k * n))
        # eta = sqrt(logk/kn) is best theoretical
        # eta = np.sqrt(np.log(k) / n)

    # EXP3 state
    S_hat = np.zeros(k)

    # tracking
    actions = np.zeros(n, dtype=int)
    quality_regret = np.zeros(n)
    cost_regret = np.zeros(n)
    simple_regret = np.zeros(n)

    # hindsight optimal arm
    cumulative_rewards = rewards.sum(axis=0)
    m_star = np.argmax(cumulative_rewards)

    # feasible set: arms with rewards >= (1-alpha) * best_reward
    feasible_threshold = (1 - alpha) * cumulative_rewards[m_star]
    feasible_arms = np.where(cumulative_rewards >= feasible_threshold)[0]

    # optimal cost arm among feasible set
    optimal_cost_arm = feasible_arms[np.argmin(costs[feasible_arms])]
    optimal_cost = costs[optimal_cost_arm]

    # exploration parameter (constant across time)
    gamma = min(1.0, k * eta)

    for t in range(n):
        # compute probability distribution
        logits = eta * S_hat
        # stability
        logits -= np.max(logits)      
        weights = np.exp(logits)
        P = weights / weights.sum()

        # mix with uniform exploration
        P = (1 - gamma) * P + gamma / k

        # sample action
        arm = rng.choice(k, p=P)
        actions[t] = arm

        reward = rewards[t, arm]

        # importance-weighted estimate
        X_hat = np.zeros(k)
        X_hat[arm] = reward / P[arm]

        # update
        S_hat += X_hat

        # regret calculations
        best_reward = rewards[t, m_star]
        simple_regret[t] = best_reward - reward
        quality_regret[t] = max((1 - alpha) * best_reward - reward, 0.0)
        cost_regret[t] = max(costs[arm] - optimal_cost, 0.0)

    # cumulative regrets
    quality_regret = np.cumsum(quality_regret)
    cost_regret = np.cumsum(cost_regret)
    simple_regret = np.cumsum(simple_regret)
    total_regret = quality_regret + cost_regret

    return {
        "actions": actions,
        "quality_regret": quality_regret,
        "cost_regret": cost_regret,
        "total_regret": total_regret,
        "simple_regret": simple_regret,
    }

# simulate averaged EXP3 performance (expected regret)
def simulate_exp3_avg(
        rewards,
        costs,
        alpha,
        eta=None,
        n_runs=50,
        seed=42,
        regenerate_instance=False,
        instance_fn=None,   # pass generate_adversarial_instance if needed
        instance_kwargs=None
):
    """
    Runs EXP3 multiple times and returns averaged regrets.

    Parameters
    ----------
    rewards, costs : fixed instance (used if regenerate_instance=False)
    n_runs : number of independent runs
    regenerate_instance : whether to resample environment each run
    instance_fn : function to regenerate instance
    instance_kwargs : args for instance_fn
    """

    n, k = rewards.shape

    # accumulators
    avg_quality = np.zeros(n)
    avg_cost = np.zeros(n)
    avg_total = np.zeros(n)
    avg_simple = np.zeros(n)

    for run in range(n_runs):
        # ensure different randomness across runs but reproducible with master seed
        run_seed = seed + run  

        # optionally regenerate instance
        if regenerate_instance:
            assert instance_fn is not None
            rewards_run, costs_run = instance_fn(seed=run_seed, **(instance_kwargs or {}))
        else:
            rewards_run, costs_run = rewards, costs

        result = simulate_exp3(
            rewards_run,
            costs_run,
            alpha,
            eta=eta,
            seed=run_seed
        )

        avg_quality += result["quality_regret"]
        avg_cost += result["cost_regret"]
        avg_total += result["total_regret"]
        avg_simple += result["simple_regret"]

    # average
    avg_quality /= n_runs
    avg_cost /= n_runs
    avg_total /= n_runs
    avg_simple /= n_runs

    return {
        "quality_regret": avg_quality,
        "cost_regret": avg_cost,
        "total_regret": avg_total,
        "simple_regret": avg_simple
    }

# Main experiment: study regret scaling with horizon n
def regret_vs_horizon_full_analysis(
    seed=42,
    k=10,
    alpha=0.1,
    horizons=(10, 100, 1000, 10000),
    n_runs=1000
):
    """
    Analyze scaling of different regret types vs horizon.

    Tracks:
    - total regret
    - simple regret
    - quality regret
    - cost regret
    """
    # store results
    total_vals = []
    simple_vals = []
    quality_vals = []
    cost_vals = []

    # STEP 1–2: run experiments
    for n in horizons:
        print(f"Running n = {n}")

        rewards_n, costs_n = generate_adversarial_instance(
            n=n,
            k=k,
            regime_type="switching",   
            seed=seed + n,
            # num_segments=max(2, int(np.sqrt(n))) 
            # num_segments = 5 works           
            num_segments=5
        )

        result = simulate_exp3_avg(
            rewards_n,
            costs_n,
            alpha=alpha,
            n_runs=n_runs,
            seed=seed
        )

        total_vals.append(result["total_regret"][-1])
        simple_vals.append(result["simple_regret"][-1])
        quality_vals.append(result["quality_regret"][-1])
        cost_vals.append(result["cost_regret"][-1])

    # convert to arrays
    horizons = np.array(horizons)
    total_vals = np.array(total_vals)
    simple_vals = np.array(simple_vals)
    quality_vals = np.array(quality_vals)
    cost_vals = np.array(cost_vals)

    # STEP 3: fit slopes
    def fit_slope(x, y):
        return np.polyfit(np.log(x), np.log(y), 1)[0]

    slope_total = fit_slope(horizons, total_vals)
    slope_simple = fit_slope(horizons, simple_vals)
    slope_quality = fit_slope(horizons, quality_vals)
    slope_cost = fit_slope(horizons, cost_vals)

    print("\n=== Scaling Laws ===")
    print(f"Total Regret   ~ n^{slope_total:.3f}")
    print(f"Simple Regret  ~ n^{slope_simple:.3f}")
    print(f"Quality Regret ~ n^{slope_quality:.3f}")
    print(f"Cost Regret    ~ n^{slope_cost:.3f}")

    # STEP 4: plotting (4 subplots)
    plt.figure(figsize=(12, 8))

    def plot_one(idx, values, title, slope):
        plt.subplot(2, 2, idx)
        plt.loglog(horizons, values, marker='o')
        # fitted line
        a, b = np.polyfit(np.log(horizons), np.log(values), 1)
        fitted = np.exp(b) * horizons**a
        plt.loglog(horizons, fitted, linestyle='--')
        plt.title(f"{title}\n(slope ≈ {slope:.2f})")
        plt.xlabel("n")
        plt.ylabel("Regret")
        plt.grid(True, which="both")

    plot_one(1, total_vals, "Total Regret", slope_total)
    plot_one(2, simple_vals, "Simple Regret", slope_simple)
    plot_one(3, quality_vals, "Quality Regret", slope_quality)
    plot_one(4, cost_vals, "Cost Regret", slope_cost)

    plt.tight_layout()
    plt.savefig("regret_loglog.png", dpi=300, bbox_inches='tight')
    plt.show()

    # STEP 5: normalized plots (R_n / sqrt(n))
    sqrt_n = np.sqrt(horizons)

    total_norm = total_vals / sqrt_n
    simple_norm = simple_vals / sqrt_n
    quality_norm = quality_vals / sqrt_n
    cost_norm = cost_vals / sqrt_n

    plt.figure(figsize=(12, 8))

    def plot_norm(idx, values, title):
        plt.subplot(2, 2, idx)
        plt.plot(horizons, values, marker='o')
        plt.xscale("log")

        # horizontal reference line (mean level)
        mean_val = np.mean(values)
        plt.axhline(y=mean_val, linestyle='--')

        plt.title(f"{title}\n(mean ≈ {mean_val:.3f})")
        plt.xlabel("n")
        plt.ylabel("Regret / sqrt(n)")
        plt.grid(True)

    plot_norm(1, total_norm, "Total Regret / sqrt(n)")
    plot_norm(2, simple_norm, "Simple Regret / sqrt(n)")
    plot_norm(3, quality_norm, "Quality Regret / sqrt(n)")
    plot_norm(4, cost_norm, "Cost Regret / sqrt(n)")

    plt.tight_layout()
    plt.savefig("regret_normalized.png", dpi=300, bbox_inches='tight')
    plt.show()

    return {
        "horizons": horizons,
        "total": total_vals,
        "simple": simple_vals,
        "quality": quality_vals,
        "cost": cost_vals,
        "slopes": {
            "total": slope_total,
            "simple": slope_simple,
            "quality": slope_quality,
            "cost": slope_cost
        }
    }

# Main experiment: study regret scaling with number of arms k
def regret_vs_arms_full_analysis(
    seed=42,
    n=10000,   # FIXED horizon
    alpha=0.1,
    k_values=(100, 200, 400, 800),
    n_runs=500
):
    """
    Analyze scaling of different regret types vs number of arms k.

    Tracks:
    - total regret
    - simple regret
    - quality regret
    - cost regret
    """

    # store results
    total_vals = []
    simple_vals = []
    quality_vals = []
    cost_vals = []

    # STEP 1–2: run experiments
    for k in k_values:
        print(f"Running k = {k}")

        rewards_k, costs_k = generate_adversarial_instance(
            n=n,
            k=k,
            regime_type="switching",
            seed=seed + k,
            num_segments=10
        )

        result = simulate_exp3_avg(
            rewards_k,
            costs_k,
            alpha=alpha,
            n_runs=n_runs,
            seed=seed
        )

        total_vals.append(result["total_regret"][-1])
        simple_vals.append(result["simple_regret"][-1])
        quality_vals.append(result["quality_regret"][-1])
        cost_vals.append(result["cost_regret"][-1])

    # convert to arrays
    k_values = np.array(k_values)
    total_vals = np.array(total_vals)
    simple_vals = np.array(simple_vals)
    quality_vals = np.array(quality_vals)
    cost_vals = np.array(cost_vals)

    # STEP 3: fit slopes
    def fit_slope(x, y):
        return np.polyfit(np.log(x), np.log(y), 1)[0]

    slope_total = fit_slope(k_values, total_vals)
    slope_simple = fit_slope(k_values, simple_vals)
    slope_quality = fit_slope(k_values, quality_vals)
    slope_cost = fit_slope(k_values, cost_vals)

    print("\n=== Scaling Laws (vs k) ===")
    print(f"Total Regret   ~ k^{slope_total:.3f}")
    print(f"Simple Regret  ~ k^{slope_simple:.3f}")
    print(f"Quality Regret ~ k^{slope_quality:.3f}")
    print(f"Cost Regret    ~ k^{slope_cost:.3f}")

    # STEP 4: plotting (same structure)
    plt.figure(figsize=(12, 8))

    def plot_one(idx, values, title, slope):
        plt.subplot(2, 2, idx)
        plt.loglog(k_values, values, marker='o')

        a, b = np.polyfit(np.log(k_values), np.log(values), 1)
        fitted = np.exp(b) * k_values**a
        plt.loglog(k_values, fitted, linestyle='--')

        plt.title(f"{title}\n(slope ≈ {slope:.2f})")
        plt.xlabel("k")
        plt.ylabel("Regret")
        plt.grid(True, which="both")

    plot_one(1, total_vals, "Total Regret", slope_total)
    plot_one(2, simple_vals, "Simple Regret", slope_simple)
    plot_one(3, quality_vals, "Quality Regret", slope_quality)
    plot_one(4, cost_vals, "Cost Regret", slope_cost)

    plt.tight_layout()
    plt.savefig("regret_vs_k_loglog.png", dpi=300, bbox_inches='tight')
    plt.show()

    return {
        "k_values": k_values,
        "total": total_vals,
        "simple": simple_vals,
        "quality": quality_vals,
        "cost": cost_vals,
        "slopes": {
            "total": slope_total,
            "simple": slope_simple,
            "quality": slope_quality,
            "cost": slope_cost
        }
    }

# result = regret_vs_horizon_full_analysis(
#     seed=42,
#     k=10,
#     alpha=0.2,
#     # horizons=(1000, 2000, 4000, 8000, 16000), (best)
#     horizons=(1000, 2000, 4000, 8000, 16000),
#     n_runs=500   # start smaller for speed
# )

result_k = regret_vs_arms_full_analysis(
    seed=42,
    n=3000,                 # keep fixed
    alpha=0.2,
    k_values=(10, 50, 100, 500, 1000),
    n_runs=250
)