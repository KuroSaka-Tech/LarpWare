import modal

app = modal.App("larpware-api")

model_cache = modal.Volume.from_name(
    "larpware-model-cache",
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .env({
        "HF_HOME": "/cache/huggingface",
        "TORCH_HOME": "/cache/torch",
    })
    .add_local_dir(
        ".",
        remote_path="/app",
        ignore=[
            ".git",
            ".env*",
            ".venv",
            "venv",
            "__pycache__",
            "*.pyc",
            "node_modules",
            "data",
            "raw_data",
            "training",
            "analysis_logs.db",
        ],
    )
)

@app.function(
    image=image,
    memory=4096,
    timeout=180,
    scaledown_window=120,
    min_containers=0,
    max_containers=2,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_name("larpware-env")],
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def serve():
    import os
    import sys

    sys.path.insert(0, "/app")
    os.chdir("/app")

    from app.main import app as fastapi_app

    return fastapi_app
