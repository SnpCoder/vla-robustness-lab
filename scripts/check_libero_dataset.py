import os
os.environ.setdefault("https_proxy", "http://127.0.0.1:7890")
os.environ.setdefault("http_proxy", "http://127.0.0.1:7890")

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    ds = LeRobotDataset("lerobot/libero", video_backend="torchcodec")
    print("episodes:", ds.meta.total_episodes, "frames:", ds.meta.total_frames, "fps:", ds.meta.fps)
    print("tasks count:", ds.meta.total_tasks)
    print("features:", list(ds.meta.features.keys()))

    sample = ds[0]
    print("sample task:", sample["task"])
    for k, v in sample.items():
        if hasattr(v, "shape"):
            print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")


if __name__ == "__main__":
    main()
