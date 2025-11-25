# water_env.py
import numpy as np
import math

class WaterEnv:
    """
    Two-tank urban/residential water environment.
    Returns both continuous observation and discrete tuple.
    Episode length: 24 steps (hours).
    """
    def __init__(self,
                 max_main=8000.0,
                 max_roof=2000.0,
                 pump_low_rate=250.0,
                 pump_high_rate=600.0,
                 municipal_inflow_rate=400.0,
                 leakage_main=5.0,
                 leakage_roof=2.0,
                 energy_per_l=0.0010,
                 dt=1.0,
                 episode_hours=24,
                 level_bins=24):
        self.max_main = max_main
        self.max_roof = max_roof
        self.pump_low_rate = pump_low_rate
        self.pump_high_rate = pump_high_rate
        self.municipal_inflow_rate = municipal_inflow_rate
        self.leakage_main = leakage_main
        self.leakage_roof = leakage_roof
        self.energy_per_l = energy_per_l
        self.dt = dt
        self.episode_hours = episode_hours
        self.level_bins = level_bins

        # time-varying electricity price (toy realistic)
        p = np.ones(24) * 1.0
        p[6:10] = 2.2
        p[17:21] = 2.8
        p[0:3] = 0.8
        self.price_schedule = p

        # supply windows
        self.supply_windows = [(1,5),(18,19)]
        self.action_space = [0,1,2,3]  # 0 idle,1 pump_low,2 pump_high,3 route_direct
        self.n_actions = len(self.action_space)

        # penalties
        self.shortage_penalty_per_l = 8.0
        self.overflow_penalty_per_l = 0.05
        self.switch_penalty = 0.05

        self.reset()

    def _supply_available(self, hour):
        return any(hour in range(a,b+1) for (a,b) in self.supply_windows)

    def _sample_demand(self, hour):
        morning_peak = math.exp(-0.5*((hour-7)/2.0)**2)
        evening_peak = math.exp(-0.5*((hour-19)/2.0)**2)
        mean = 300 + 800*(0.6*morning_peak + 0.6*evening_peak)
        val = np.random.normal(mean, 60.0)
        return max(0.0, val)

    def reset(self):
        self.hour = 0
        self.t = 0
        self.main_level = self.max_main * 0.30   # 30% full
        self.roof_level = self.max_roof * 0.25   # 25% full
        self.last_action = 0
        return self._get_obs()

    def _get_obs(self):
        obs_cont = np.array([
            self.main_level / self.max_main,
            self.roof_level / self.max_roof,
            self.hour / (self.episode_hours - 1),
            float(self._supply_available(self.hour)),
            self.price_schedule[self.hour] / np.max(self.price_schedule)
        ], dtype=np.float32)
        obs_disc = (int(obs_cont[0]*(self.level_bins-1)), int(obs_cont[1]*(self.level_bins-1)),
                    self.hour, int(obs_cont[3]), int(round(obs_cont[4]*2)))
        return obs_cont, obs_disc

    def step(self, action):
        obs_cont, _ = self._get_obs()
        demand = self._sample_demand(self.hour)
        supply_flag = self._supply_available(self.hour)

        if action == 1:
            pump_flow = min(self.pump_low_rate * self.dt, self.main_level)
        elif action == 2:
            pump_flow = min(self.pump_high_rate * self.dt, self.main_level)
        else:
            pump_flow = 0.0

        direct_routed = 0.0
        if action == 3 and supply_flag:
            direct_routed = min(self.municipal_inflow_rate * self.dt, self.max_roof - self.roof_level)

        if supply_flag:
            self.main_level = min(self.max_main, self.main_level + self.municipal_inflow_rate * self.dt)

        pump_flow = min(pump_flow, self.main_level)
        self.main_level -= pump_flow
        self.roof_level += pump_flow
        self.roof_level += direct_routed

        self.main_level = max(0.0, self.main_level - self.leakage_main * self.dt)
        self.roof_level = max(0.0, self.roof_level - self.leakage_roof * self.dt)

        served = min(demand, self.roof_level)
        self.roof_level -= served
        shortage = demand - served

        overflow = max(0.0, self.roof_level - self.max_roof)
        if overflow > 0:
            self.roof_level = self.max_roof

        energy_used = pump_flow * self.energy_per_l
        energy_cost = energy_used * self.price_schedule[self.hour]

        reward = -(energy_cost + self.shortage_penalty_per_l * shortage + self.overflow_penalty_per_l * overflow)
        if action != self.last_action:
            reward -= self.switch_penalty

        info = {"demand": demand, "served": served, "shortage": shortage, "overflow": overflow,
                "energy_cost": energy_cost, "main_level": self.main_level, "roof_level": self.roof_level,
                "hour": self.hour, "supply": supply_flag}

        self.last_action = action
        self.hour = (self.hour + 1) % self.episode_hours
        self.t += 1
        done = (self.t >= self.episode_hours)

        next_obs_cont, next_obs_disc = self._get_obs()
        return (next_obs_cont, next_obs_disc), reward, done, info
