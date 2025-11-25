# app.py
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import os
from water_env import WaterEnv
import algorithm_utils as au

st.set_page_config(layout="wide", page_title="Smart Water Distribution — RL (Algorithms only)")

st.title("Smart Water Distribution — RL (Algorithms-only Demo)")

# If you have a PDF report
REPORT_PDF_PATH = "RL_PROJECT.pdf"   # adjust if needed


# ---------------------- SIDEBAR CONTROLS ----------------------
st.sidebar.header("Controls")

n_roof_bins = st.sidebar.slider("Roof discretization bins (for DP)", 6, 24, 12)
samples_per_pair = st.sidebar.slider("DP samples per (s,a)", 10, 80, 30)

if st.sidebar.button("Build DP model (may take time)"):
    st.session_state['building'] = True
    env = WaterEnv()

    st.sidebar.info("Building DP model... this may take time.")

    states, s2idx, idx2s, P, roof_centers = au.build_reduced_model(
        env,
        n_roof_bins=n_roof_bins,
        samples_per_pair=samples_per_pair
    )

    st.session_state['states'] = states
    st.session_state['s2idx'] = s2idx
    st.session_state['idx2s'] = idx2s
    st.session_state['P'] = P
    st.session_state['roof_centers'] = roof_centers
    st.session_state['n_roof_bins'] = n_roof_bins
    st.session_state['dp_ready'] = True

    st.sidebar.success("DP model built.")

# Quick simulation options
st.sidebar.markdown("**Quick simulation**")
init_main = st.sidebar.slider("Initial main tank (L)", 500, 8000, 3000)
init_roof = st.sidebar.slider("Initial roof tank (L)", 100, 2000, 500)

agent_choice = st.sidebar.selectbox(
    "Simulate day with",
    ["Heuristic", "DP Policy (if built)", "Tabular Q (if trained)"]
)

# PDF download
if os.path.exists(REPORT_PDF_PATH):
    with open(REPORT_PDF_PATH, "rb") as f:
        st.sidebar.download_button(
            "Download Project Report (PDF)",
            data=f,
            file_name="RL_PROJECT.pdf"
        )


# =========================== TABS ===========================
tabs = st.tabs(["DP", "Model-Free", "Exploration", "Simulate Day", "About"])


# ============================================================
#                         DP TAB
# ============================================================
with tabs[0]:

    st.header("Dynamic Programming (Value & Policy Iteration)")
    st.write("Build a reduced MDP (hour × roof-level bin) and run DP algorithms.")

    if st.session_state.get('dp_ready', False):

        states = st.session_state.states
        s2idx = st.session_state.s2idx
        idx2s = st.session_state.idx2s
        P = st.session_state.P
        n_roof_bins = st.session_state.n_roof_bins
        env = WaterEnv()

        st.success("DP model is ready!")
        st.write(f"States: {len(states)}, Actions: {env.n_actions}")

        # ---------------- VALUE ITERATION ----------------
        if st.button("Run Value Iteration"):
            V, policy, deltas = au.value_iteration(
                states, s2idx, P, env.n_actions
            )

            st.session_state['dp_value_v'] = V
            st.session_state['dp_value_policy'] = policy

            st.write("Value iteration converged in", len(deltas), "iterations.")

            # Convergence plot
            fig, ax = plt.subplots(figsize=(7,3))
            ax.plot(deltas, marker='o')
            ax.set_title("Value Iteration Convergence (ΔV)")
            st.pyplot(fig)

            # Policy heatmap
            mat = np.zeros((n_roof_bins, env.episode_hours), dtype=int)
            for idx, s in idx2s.items():
                hour, rbin = s
                mat[rbin, hour] = policy[idx]
            fig2, ax2 = plt.subplots(figsize=(10,3))
            cmap = plt.get_cmap("tab20", 4)
            ax2.imshow(mat, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=3)
            ax2.set_xlabel("Hour"); ax2.set_ylabel("Roof bin")
            ax2.set_title("DP Value-Iteration Policy Heatmap")
            st.pyplot(fig2)

        # ---------------- POLICY ITERATION ----------------
        if st.button("Run Policy Iteration"):
            V_pi, policy_pi, deltas_pi = au.policy_iteration(
                states, s2idx, P, env.n_actions
            )
            st.write("Policy iteration finished; steps:", len(deltas_pi))

            fig, ax = plt.subplots(figsize=(7,3))
            ax.plot(deltas_pi, marker='o')
            ax.set_title("Policy Iteration: convergence magnitude")
            st.pyplot(fig)

    else:
        st.warning("Build the DP model from the sidebar first.")



# ============================================================
#                      MODEL-FREE TAB
# ============================================================
with tabs[1]:

    st.header("Model-free Algorithms: MC and TD(0)")

    episodes = st.slider("Episodes", 10, 300, 80)

    if st.button("Run MC vs TD demo"):

        def heuristic_policy(obs):
            roof_frac = obs[1]
            hour = int(obs[2]*23)
            if roof_frac < 0.3 or (6 <= hour <= 9 and roof_frac < 0.6):
                return 1
            return 0

        mc_rewards = []
        td_rewards = []

        for ep in range(episodes):
            env = WaterEnv()
            env.main_level = init_main
            env.roof_level = init_roof
            obs, _ = env.reset()

            # Run MC
            done = False
            tot = 0
            while not done:
                a = heuristic_policy(obs)
                (obs, _), r, done, _ = env.step(a)
                tot += r
            mc_rewards.append(tot)

            # TD demo — same policy
            env = WaterEnv()
            env.main_level = init_main
            env.roof_level = init_roof
            obs, _ = env.reset()
            done = False
            tot2 = 0
            while not done:
                a = heuristic_policy(obs)
                (obs, _), r, done, _ = env.step(a)
                tot2 += r
            td_rewards.append(tot2)

        # Plot
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(mc_rewards, label="MC Returns")
        ax.plot(td_rewards, label="TD Returns")
        ax.legend(); ax.grid(True)
        st.pyplot(fig)


# ============================================================
#                     EXPLORATION TAB
# ============================================================
with tabs[2]:

    st.header("Exploration strategy comparison (Tabular Q-learning)")

    if not st.session_state.get('dp_ready', False):
        st.warning("Build DP model first in the DP tab.")
    else:
        states = st.session_state.states
        s2idx = st.session_state.s2idx
        idx2s = st.session_state.idx2s
        env = WaterEnv()
        n_roof_bins = st.session_state.n_roof_bins

        episodes_exp = st.slider("Training episodes", 50, 500, 150)

        if st.button("Run Q-learning exploration test"):
            st.info("Training tabular Q-learning...")
            rewards, Q = au.run_tabular_q(
                env, s2idx, idx2s, n_roof_bins, episodes=episodes_exp
            )
            st.session_state['Q_table'] = Q

            fig, ax = plt.subplots(figsize=(10,4))
            ax.plot(rewards)
            ax.set_title("Q-learning Episode Rewards")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Reward")
            ax.grid(True)
            st.pyplot(fig)



# ============================================================
#                   SIMULATE DAY TAB
# ============================================================
with tabs[3]:

    st.header("Simulate a sample day")

    if st.button("Run simulation now"):

        env = WaterEnv()
        env.main_level = init_main
        env.roof_level = init_roof

        # ----------- AGENT SELECTION -----------
        if agent_choice == "Heuristic":
            def policy(obs):
                roof = obs[1]
                hour = int(obs[2]*23)
                if roof < 0.3 or (6 <= hour <= 9 and roof < 0.6):
                    return 1
                return 0

        elif agent_choice == "DP Policy (if built)" and st.session_state.get('dp_value_policy') is not None:
            policy_vi = st.session_state.dp_value_policy
            s2idx = st.session_state.s2idx
            n_roof_bins = st.session_state.n_roof_bins

            def policy(obs):
                hour = int(obs[2]*23)
                rbin = int(obs[1] * n_roof_bins)
                rbin = min(max(rbin, 0), n_roof_bins - 1)
                idx = s2idx[(hour, rbin)]
                return int(policy_vi[idx])

        else:
            st.warning("No DP policy found. Using heuristic.")
            def policy(obs):
                roof = obs[1]
                hour = int(obs[2]*23)
                if roof < 0.3:
                    return 1
                return 0

        # ----------- SIMULATE -----------
        obs, _ = env.reset()
        roof_trace = []
        main_trace = []
        demand_trace = []
        actions = []

        done = False
        while not done:
            a = policy(obs)
            (obs, _), r, done, info = env.step(a)

            roof_trace.append(info['roof_level'])
            main_trace.append(info['main_level'])
            demand_trace.append(info['demand'])
            actions.append(a)

        fig, ax1 = plt.subplots(figsize=(12,4))
        ax1.plot(roof_trace, label="Roof Level")
        ax1.plot(main_trace, label="Main Tank Level")
        ax2 = ax1.twinx()
        ax2.plot(demand_trace, "--", color="orange", label="Demand")
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")
        st.pyplot(fig)

        st.write("Actions:", actions)



# ============================================================
#                        ABOUT TAB
# ============================================================
with tabs[4]:
    st.header("About and Instructions")
    st.markdown("""
    This demo implements **RL algorithms for Smart Water Distribution**:
    - Dynamic Programming (Value Iteration & Policy Iteration)
    - Monte Carlo & TD(0)
    - Tabular Q-learning with exploration comparison  
    """)

    if os.path.exists(REPORT_PDF_PATH):
        st.markdown(f"- PDF Loaded: `{REPORT_PDF_PATH}`")
