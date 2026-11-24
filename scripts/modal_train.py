"""Run walking-policy training on a Modal CPU machine, one container per robot.

    uv run --group cloud modal run scripts/modal_train.py --robots go2,a2 --iters 1500
    uv run --group cloud modal volume get robo-dog-football-policies / policies/
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CPUS = 32

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("mujoco==4.0.1", "numpy", "pillow")
    .uv_pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_dir(ROOT / "assets", "/app/assets")
    .add_local_dir(ROOT / "scripts", "/app/scripts")
)
vol = modal.Volume.from_name("robo-dog-football-policies", create_if_missing=True)
app = modal.App("robo-dog-football-train", image=image)


@app.function(cpu=CPUS, memory=16384, timeout=4 * 3600, volumes={"/out": vol})
def train(robot: str, iters: int, envs: int):
    import os
    import subprocess

    os.makedirs("/app/policies", exist_ok=True)
    if os.path.exists("/app/policies"):
        subprocess.run("rm -rf /app/policies && ln -s /out /app/policies", shell=True, check=True)
    env = dict(os.environ, PYTHONPATH="/app/src")
    subprocess.run(
        ["python", "/app/scripts/train_walk.py", "--robot", robot, "--iters", str(iters),
         "--envs", str(envs), "--threads", str(CPUS - 8), "--torch-threads", "8"],
        check=True, env=env, cwd="/app",
    )
    vol.commit()
    return robot


@app.local_entrypoint()
def main(robots: str = "go2,a2", iters: int = 1500, envs: int = 2048):
    for r in train.starmap([(r, iters, envs) for r in robots.split(",")]):
        print("done", r)
