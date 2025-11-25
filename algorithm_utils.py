# algorithm_utils.py
import numpy as np
import random
from collections import Counter
from tqdm import trange

# We'll import WaterEnv in app.py and pass it to these functions.

def build_reduced_model(env, n_roof_bins=12, samples_per_pair=40, seed=0):
    """
    Build an empirical transition model for a reduced MDP with states (hour, roof_bin).
    Returns (states, s2idx, idx2s, P, roof_centers)
    P[(s_idx, a)] = list of (prob, next_idx, avg_reward)
    """
    random.seed(seed)
    np.random.seed(seed)

    roof_edges = np.linspace(0.0, env.max_roof, n_roof_bins + 1)
    roof_centers = 0.5 * (roof_edges[:-1] + roof_edges[1:])

    # build state list: (hour, roof_bin)
    states = []
    for hour in range(env.episode_hours):
        for rbin in range(n_roof_bins):
            states.append((hour, rbin))

    s2idx = {s: i for i, s in enumerate(states)}
    idx2s = {i: s for s, i in s2idx.items()}  # maps index -> (hour, rbin)

    trans_counts = {}
    trans_rewards = {}

    # iterate over state indices (trange wants an integer range)
    for s_idx in trange(len(states), desc="Sampling DP model"):
        hour, rbin = states[s_idx]

        for a in range(env.n_actions):
            key = (s_idx, a)
            trans_counts[key] = Counter()
            trans_rewards[key] = 0.0

            for _ in range(samples_per_pair):
                # instantiate a fresh env for each sample (default params)
                e = type(env)()
                # set reasonable starting main level and the roof level based on bin center
                e.main_level = 0.4 * e.max_main
                e.roof_level = roof_centers[rbin]
                # set the current hour to simulate this (hour) transition
                e.hour = hour
                e.t = hour

                (ncont, ndisc), r, done, info = e.step(a)

                next_roof = info.get('roof_level', 0.0)
                # clamp and compute next roof bin
                next_roof = min(max(0.0, next_roof), e.max_roof - 1e-6)
                next_rbin = int((next_roof / e.max_roof) * n_roof_bins)
                next_rbin = min(max(0, next_rbin), n_roof_bins - 1)
                next_hour = e.hour  # e.hour has been incremented by step()

                next_idx = s2idx[(next_hour, next_rbin)]
                trans_counts[key][next_idx] += 1
                trans_rewards[key] += r

    # Build probabilistic transition model P[(s_idx,a)] = [(prob, next_idx, avg_reward), ...]
    P = {}
    for key, counter in trans_counts.items():
        total = sum(counter.values())
        if total == 0:
            P[key] = []
            continue

        # average reward over all samples for this (s,a)
        avg_r_all = trans_rewards[key] / total
        lst = []
        for next_idx, cnt in counter.items():
            prob = cnt / total
            lst.append((prob, next_idx, avg_r_all))
        P[key] = lst

    return states, s2idx, idx2s, P, roof_centers


# ---------------- DP algorithms ----------------
def value_iteration(states, s2idx, P, n_actions, gamma=0.99, theta=1e-4, max_iters=1000):
    nS = len(states)
    V = np.zeros(nS)
    deltas = []
    for it in range(max_iters):
        delta = 0.0
        V_old = V.copy()
        for s_idx in range(nS):
            q_vals = []
            for a in range(n_actions):
                trans = P.get((s_idx, a), [])
                q = 0.0
                for prob, ns, r in trans:
                    q += prob * (r + gamma * V_old[ns])
                q_vals.append(q)
            v_new = max(q_vals) if len(q_vals) > 0 else 0.0
            delta = max(delta, abs(V[s_idx] - v_new))
            V[s_idx] = v_new
        deltas.append(delta)
        if delta < theta:
            break

    policy = np.zeros(len(states), dtype=int)
    for s_idx in range(len(states)):
        q_vals = []
        for a in range(n_actions):
            trans = P.get((s_idx, a), [])
            q = 0.0
            for prob, ns, r in trans:
                q += prob * (r + gamma * V[ns])
            q_vals.append(q)
        policy[s_idx] = int(np.argmax(q_vals)) if len(q_vals) > 0 else 0

    return V, policy, deltas


def policy_evaluation(policy, states, P, n_actions, gamma=0.99, theta=1e-4, max_iters=1000):
    nS = len(states)
    V = np.zeros(nS)
    for it in range(max_iters):
        delta = 0.0
        for s_idx in range(nS):
            a = int(policy[s_idx])
            q = 0.0
            trans = P.get((s_idx, a), [])
            for prob, ns, r in trans:
                q += prob * (r + gamma * V[ns])
            delta = max(delta, abs(V[s_idx] - q))
            V[s_idx] = q
        if delta < theta:
            break
    return V


def policy_iteration(states, s2idx, P, n_actions, gamma=0.99, max_iters=100):
    nS = len(states)
    policy = np.zeros(nS, dtype=int)
    deltas = []
    for it in range(max_iters):
        V = policy_evaluation(policy, states, P, n_actions, gamma=gamma)
        policy_stable = True
        for s_idx in range(nS):
            old_a = int(policy[s_idx])
            q_vals = []
            for a in range(n_actions):
                trans = P.get((s_idx, a), [])
                q = 0.0
                for prob, ns, r in trans:
                    q += prob * (r + gamma * V[ns])
                q_vals.append(q)
            best_a = int(np.argmax(q_vals)) if len(q_vals) > 0 else 0
            policy[s_idx] = best_a
            if best_a != old_a:
                policy_stable = False
        deltas.append(np.max(np.abs(V)))
        if policy_stable:
            break
    return V, policy, deltas


# ---------------- Tabular Q (for exploration and baseline) ----------------
def run_tabular_q_episode(env, s2idx, idx2s, n_roof_bins, Q, alpha=0.1, gamma=0.99, epsilon=0.2):
    # start at hour=0, roof bin chosen from current env roof
    hour = 0
    rbin = int((env.roof_level / env.max_roof) * n_roof_bins)
    s_idx = s2idx[(hour, rbin)]
    total_r = 0.0
    t = 0
    while t < env.episode_hours:
        # eps-greedy
        if random.random() < epsilon:
            a = random.randrange(env.n_actions)
        else:
            a = int(np.argmax(Q[s_idx]))
        # simulate step
        e = type(env)()
        e.main_level = env.main_level
        e.roof_level = (rbin + 0.5) * (e.max_roof / n_roof_bins)
        e.hour = idx2s[s_idx][0]
        (ncont, ndisc), r, done, info = e.step(a)
        next_roof = info['roof_level']
        next_rbin = int((next_roof / e.max_roof) * n_roof_bins)
        next_rbin = min(max(0, next_rbin), n_roof_bins - 1)
        next_hour = e.hour
        next_idx = s2idx[(next_hour, next_rbin)]
        Q[s_idx, a] = Q[s_idx, a] + alpha * (r + gamma * np.max(Q[next_idx]) - Q[s_idx, a])
        total_r += r
        s_idx = next_idx
        rbin = next_rbin
        t += 1
    return total_r


def run_tabular_q(env, s2idx, idx2s, n_roof_bins, episodes=150, alpha=0.1, gamma=0.99, epsilon=0.4):
    nS = len(s2idx)
    nA = env.n_actions
    Q = np.zeros((nS, nA))
    rewards = []
    for ep in range(episodes):
        r = run_tabular_q_episode(env, s2idx, idx2s, n_roof_bins, Q, alpha=alpha, gamma=gamma, epsilon=epsilon)
        rewards.append(r)
        epsilon = max(0.02, epsilon * 0.995)
    return rewards, Q


# ---------------- Model-free episodic wrappers (simple interfaces) ----------------
def run_mc_episode(env, policy_fn):
    """
    Run a full-episode Monte Carlo using policy_fn(action = policy_fn(state)).
    policy_fn is a call that returns action given observation (obs_cont).
    Return total reward (sum).
    """
    obs, _ = env.reset()
    total = 0.0
    done = False
    while not done:
        a = policy_fn(obs)
        (obs, _), r, done, info = env.step(a)
        total += r
    return total


def run_td0_episode(env, q_table, policy_fn, alpha=0.1, gamma=0.99):
    obs, _ = env.reset()
    total = 0.0
    done = False
    while not done:
        a = policy_fn(obs)
        (next_obs, _), r, done, info = env.step(a)
        # TD update using simple value function approximated from q_table (not table here)
        # For simple plotting, just accumulate reward
        total += r
        obs = next_obs
    return total

# SARSA & Q-learning will be demonstrated in tabular reduced MDP (use run_tabular_q)
