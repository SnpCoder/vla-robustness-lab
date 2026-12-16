import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
os.environ.setdefault(
    "__EGL_VENDOR_LIBRARY_FILENAMES",
    "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
)

from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env


def main():
    cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0])
    envs = make_env(cfg, n_envs=1)
    env = envs["libero_spatial"][0]

    obs, info = env.reset(seed=42)
    print("obs keys:", list(obs.keys()))
    for k, v in obs.items():
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}, min={v.min()}, max={v.max()}")
    print("action_space:", env.single_action_space)

    action = env.action_space.sample()
    obs2, reward, terminated, truncated, info2 = env.step(action)
    print("step ok! reward:", reward, "terminated:", terminated, "truncated:", truncated)
    env.close()


if __name__ == "__main__":
    main()
