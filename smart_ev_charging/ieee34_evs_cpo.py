"""Train CPO on the GridAges IEEE34 EV smart-charging environment.

This is the CPO counterpart of ieee34_evs_ppo.py.

Important CPO convention used here:
    reward objective  = GridAges raw reward
    constraint cost   = info["s"] (GridAges safety value)

Therefore ``safety_scale`` is set to 0.0 so the safety cost is NOT also
subtracted from the environment reward. CPO receives the safety signal
separately through ``cost_key="s"``.

Episodes are 48 half-hour steps:
    08:00 today -> 07:30 next day
with the terminal boundary at 08:00 the following day.
"""
import os
from pathlib import Path

import numpy as np
import ray
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.tune.registry import register_env
from torch.utils.tensorboard import SummaryWriter

from ray.rllib.algorithms.cpo import CPOConfig
from gridages.envs.single_agent.ev_charging.ieee34_evs import IEEE34Env


# ---------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------
NUM_ENV_RUNNERS = 1
NUM_CPUS_PER_ENV_RUNNER = 1
NUM_LEARNERS = 0
NUM_CPUS_PER_LEARNER = 1
NUM_GPUS_PER_LEARNER = 0

TRAINING_ITERATIONS = 100000
CHECKPOINT_FREQ = 100

# CPO constraint.  GridAges places its per-step safety signal in info["s"].
# With the migrated CPO implementation, cost_limit is applied to the mean
# sampled per-step cost.  Zero therefore asks CPO for no safety violation.
COST_KEY = "s"
COST_LIMIT = 0.0

# A multiple of the 48-step episode length keeps the requested training batch
# naturally aligned with complete daily trajectories.
TRAIN_BATCH_SIZE = 4800
MINIBATCH_SIZE = 256
NUM_VALUE_EPOCHS = 10

CHECKPOINT_DIR = Path.home() / "ray_results" / "ieee34_evs" / "cpo_checkpoints"


# ---------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------
def make_env(env_config):
    return IEEE34Env(env_config=env_config)


register_env("gridages-ieee34-ev-cpo", make_env)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _unwrap_single_env(env):
    """Return IEEE34Env from RLlib/Gymnasium single-env wrappers."""
    current = env

    # RLlib vector env wrapper.
    if hasattr(current, "envs") and len(current.envs) > 0:
        current = current.envs[0]

    if hasattr(current, "unwrapped"):
        current = current.unwrapped

    return current


# ---------------------------------------------------------------------
# Training metrics
# ---------------------------------------------------------------------
class IEEE34CPOTrainingMetrics(RLlibCallback):
    """Log objective, CPO cost, and feeder operating metrics."""

    def __init__(self):
        super().__init__()
        self.writer = None
        self.global_step = 0
        self.episode_count = 0

    def _init_writer(self):
        if self.writer is None:
            pid = os.getpid()
            logdir = (
                Path.home()
                / "ray_results"
                / "ieee34_evs"
                / "cpo"
                / f"pid{pid}"
            )
            logdir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(logdir))

    def on_episode_created(self, *, episode, **kwargs):
        self._init_writer()

        episode.custom_data["raw_reward"] = []
        episode.custom_data["cost"] = []
        episode.custom_data["min_voltage"] = []
        episode.custom_data["max_voltage"] = []
        episode.custom_data["max_line_loading"] = []
        episode.custom_data["max_trafo_loading"] = []

    def on_episode_step(self, *, episode, env, **kwargs):
        base_env = _unwrap_single_env(env)

        # These are the same GridAges quantities used by the PPO script.
        raw_reward = float(np.sum(list(base_env.reward.values())))
        cost = float(np.sum(list(base_env.safety.values())))

        episode.custom_data["raw_reward"].append(raw_reward)
        episode.custom_data["cost"].append(cost)

        if base_env.net.get("converged", False):
            if len(base_env.net.res_bus):
                vm = base_env.net.res_bus["vm_pu"].to_numpy(dtype=float)
                episode.custom_data["min_voltage"].append(
                    float(np.nanmin(vm))
                )
                episode.custom_data["max_voltage"].append(
                    float(np.nanmax(vm))
                )

            if len(base_env.net.res_line):
                loading = base_env.net.res_line[
                    "loading_percent"
                ].to_numpy(dtype=float)
                episode.custom_data["max_line_loading"].append(
                    float(np.nanmax(loading))
                )

            if len(base_env.net.res_trafo):
                loading = base_env.net.res_trafo[
                    "loading_percent"
                ].to_numpy(dtype=float)
                episode.custom_data["max_trafo_loading"].append(
                    float(np.nanmax(loading))
                )

        if self.writer is not None:
            self.writer.add_scalar(
                "train_step/raw_reward",
                raw_reward,
                self.global_step,
            )
            self.writer.add_scalar(
                "train_step/cpo_cost",
                cost,
                self.global_step,
            )

        self.global_step += 1

    def on_episode_end(self, *, episode, env, metrics_logger, **kwargs):
        base_env = _unwrap_single_env(env)

        ep_raw_reward = float(
            np.sum(episode.custom_data["raw_reward"])
        )
        ep_cost = float(
            np.sum(episode.custom_data["cost"])
        )
        mean_step_cost = float(
            np.mean(episode.custom_data["cost"])
        ) if episode.custom_data["cost"] else np.nan

        # _grid_p_history is maintained by IEEE34Env._reward_and_safety().
        if len(base_env._grid_p_history):
            p = np.asarray(base_env._grid_p_history, dtype=float)
            final_pvr = float(base_env._pvr(p))
            peak_grid_p_mw = float(np.nanmax(p))
        else:
            final_pvr = np.nan
            peak_grid_p_mw = np.nan

        min_voltage = (
            float(np.min(episode.custom_data["min_voltage"]))
            if episode.custom_data["min_voltage"]
            else np.nan
        )
        max_voltage = (
            float(np.max(episode.custom_data["max_voltage"]))
            if episode.custom_data["max_voltage"]
            else np.nan
        )
        max_line_loading = (
            float(np.max(episode.custom_data["max_line_loading"]))
            if episode.custom_data["max_line_loading"]
            else np.nan
        )
        max_trafo_loading = (
            float(np.max(episode.custom_data["max_trafo_loading"]))
            if episode.custom_data["max_trafo_loading"]
            else np.nan
        )

        metrics_logger.log_value(
            "ep_raw_reward",
            ep_raw_reward,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_cpo_cost",
            ep_cost,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_mean_step_cost",
            mean_step_cost,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_final_pvr",
            final_pvr,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_peak_grid_p_mw",
            peak_grid_p_mw,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_min_voltage_pu",
            min_voltage,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_max_voltage_pu",
            max_voltage,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_max_line_loading_percent",
            max_line_loading,
            reduce="mean",
            window=20,
        )
        metrics_logger.log_value(
            "ep_max_trafo_loading_percent",
            max_trafo_loading,
            reduce="mean",
            window=20,
        )

        if self.writer is not None:
            self.writer.add_scalar(
                "train_episode/raw_reward",
                ep_raw_reward,
                self.episode_count,
            )
            self.writer.add_scalar(
                "train_episode/cpo_cost",
                ep_cost,
                self.episode_count,
            )
            self.writer.add_scalar(
                "train_episode/mean_step_cost",
                mean_step_cost,
                self.episode_count,
            )

            if np.isfinite(final_pvr):
                self.writer.add_scalar(
                    "train_episode/final_pvr",
                    final_pvr,
                    self.episode_count,
                )
            if np.isfinite(peak_grid_p_mw):
                self.writer.add_scalar(
                    "train_episode/peak_grid_p_mw",
                    peak_grid_p_mw,
                    self.episode_count,
                )
            if np.isfinite(min_voltage):
                self.writer.add_scalar(
                    "train_episode/min_voltage_pu",
                    min_voltage,
                    self.episode_count,
                )
            if np.isfinite(max_voltage):
                self.writer.add_scalar(
                    "train_episode/max_voltage_pu",
                    max_voltage,
                    self.episode_count,
                )
            self.writer.add_scalar(
                "train_episode/residential_001_ev_soc",
                base_env.devices['RESIDENTIAL_EV_001'].state.soc,
                self.episode_count,
            )

        self.episode_count += 1

    def on_algorithm_end(self, **kwargs):
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()


# ---------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------
ENV_CONFIG = {
    "train": True,
    "ev_level": "none",
    "control_mode": "rl",
    "episode_length": 48,
    "dt": 0.5,
    "start_hour": 8.0,
    "store_info": [
        "bus_voltage",
        "line_loading",
        "operating_cost",
    ],
    "store_arrays": False,
    "store_summaries": True,

    # CPO handles safety as a separate constraint.  Do not also subtract
    # the safety penalty from the reward returned by the environment.
    "reward_scale": 1.0,
    "safety_scale": 100.0,
    "max_penalty": 100.0,
    "penalize_safety": True,

    # Same objective terms as the supplied PPO training script.
    "pvr_weight": 2.0,
    "terminal_pvr_weight": 10.0,
    # "unmet_weight": 100.0,
    "price_weight": 0.0,
}


# ---------------------------------------------------------------------
# Neural-network configuration
# ---------------------------------------------------------------------
MODEL_CONFIG = DefaultModelConfig(
    fcnet_hiddens=[256, 256],
    fcnet_activation="relu",
    fcnet_use_layernorm=False,
    head_fcnet_hiddens=[256, 128],
    head_fcnet_activation="relu",
    head_fcnet_use_layernorm=False,
    vf_share_layers=False,
    free_log_std=True,
    log_std_clip_param=5.0,
)


# ---------------------------------------------------------------------
# CPO configuration
# ---------------------------------------------------------------------
config = (
    CPOConfig()
    .environment(
        env="gridages-ieee34-ev-cpo",
        env_config=ENV_CONFIG,
        disable_env_checking=False,
    )
    .framework("torch")
    .rl_module(
        model_config=MODEL_CONFIG,
    )
    .env_runners(
        num_env_runners=NUM_ENV_RUNNERS,
        num_envs_per_env_runner=1,
        num_cpus_per_env_runner=NUM_CPUS_PER_ENV_RUNNER,
        num_gpus_per_env_runner=0,
        batch_mode="complete_episodes",
        explore=True,
    )
    .learners(
        num_learners=NUM_LEARNERS,
        num_cpus_per_learner=NUM_CPUS_PER_LEARNER,
        num_gpus_per_learner=NUM_GPUS_PER_LEARNER,
    )
    .training(
        # Standard return/advantage settings.
        gamma=0.99,
        lambda_=0.97,

        # Batch/value-function settings.
        train_batch_size_per_learner=TRAIN_BATCH_SIZE,
        minibatch_size=MINIBATCH_SIZE,
        num_epochs=NUM_VALUE_EPOCHS,

        # Original CPO trust-region settings.
        max_kl=0.01,
        cg_iters=10,
        cg_damping=0.02,
        line_search_iters=10,
        ls_backtrack_coeff=0.5,

        # Constraint signal from GridAges info["s"].
        cost_key=COST_KEY,
        cost_limit=COST_LIMIT,

        # Reward- and cost-value-function training.
        vf_lr=3e-4,
        cost_vf_lr=3e-4,
        vf_iters=10,

        entropy_coeff=0.0,
    )
    .callbacks(
        callbacks_class=IEEE34CPOTrainingMetrics,
    )
)


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------
def main():
    ray.init(ignore_reinit_error=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    algo = config.build_algo()

    try:
        for iteration in range(1, TRAINING_ITERATIONS + 1):
            result = algo.train()

            env_metrics = result.get("env_runners", {})
            learner_metrics = result.get("learners", {})

            episode_return = env_metrics.get("episode_return_mean", np.nan)
            raw_reward = env_metrics.get("ep_raw_reward", np.nan)
            cpo_cost = env_metrics.get("ep_cpo_cost", np.nan)
            mean_step_cost = env_metrics.get("ep_mean_step_cost", np.nan)
            final_pvr = env_metrics.get("ep_final_pvr", np.nan)
            peak_mw = env_metrics.get("ep_peak_grid_p_mw", np.nan)

            print(
                f"iter={iteration:6d}  "
                f"return={episode_return:10.4f}  "
                f"raw_reward={raw_reward:10.4f}  "
                f"ep_cost={cpo_cost:10.4f}  "
                f"mean_cost={mean_step_cost:10.6f}  "
                f"PVR={final_pvr:8.4f}  "
                f"peak_MW={peak_mw:8.4f}"
            )

            # Keep learner output available during early debugging without
            # assuming a particular nested metric layout across Ray versions.
            if iteration == 1:
                print("Learner metric keys:", learner_metrics.keys())

            if iteration % CHECKPOINT_FREQ == 0:
                checkpoint_path = algo.save_to_path(
                    str(CHECKPOINT_DIR / f"iter_{iteration:06d}")
                )
                print(f"Checkpoint saved: {checkpoint_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    finally:
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
