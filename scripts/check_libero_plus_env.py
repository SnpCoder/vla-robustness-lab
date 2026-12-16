from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env


def main():
    cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0], is_libero_plus=True)
    envs = make_env(cfg, n_envs=1)
    env = envs["libero_spatial"][0]

    obs, info = env.reset(seed=42)
    print("LIBERO-plus obs keys:", list(obs.keys()))
    for k, v in obs.items():
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}, min={v.min()}, max={v.max()}")
    action = env.action_space.sample()
    obs2, reward, terminated, truncated, info2 = env.step(action)
    print("LIBERO-plus step ok! reward:", reward)
    env.close()


if __name__ == "__main__":
    main()
