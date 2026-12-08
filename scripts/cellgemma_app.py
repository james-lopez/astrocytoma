#!/usr/bin/env python3
"""Set up, start and stop CellGemma on an Apple silicon Mac.

    setup    install the Python environment, download the model and convert it to MLX
    start    start the web app (runs setup first if anything is missing) and open it
    stop     stop the web app and free the model's memory
    status   say whether the app is running and where its files are
    check    report this Mac's chip, memory and free disk against the requirements
    slim     delete the full-precision download after conversion to reclaim ~15.5 GB

Use the wrappers in the repository root (./setup.sh, ./start.sh, ./stop.sh). They find
a Python interpreter for this script. It uses only the standard library.
"""

import argparse
import http.client
import json
import os
import platform
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .download_model import TESTED_REVISION
else:
    from download_model import TESTED_REVISION

ROOT = Path(__file__).resolve().parents[1]
LABEL = "local.cellgemma-mlx.app"
HOST = "127.0.0.1"
MLX_PORT, WEB_PORT = 18790, 18792
URL = f"http://{HOST}:{WEB_PORT}/"
GB = 10**9
PYTHON = "3.12"
CONSTRAINTS = "requirements/macos-arm64-py312.txt"
EXTRAS = "."
# Disk needed per step, with headroom: environment, full download, helper files, conversion.
ENV_SIZE, SOURCE_SIZE, HELPER_SIZE = 2 * GB, 16 * GB, GB // 4
MLX_SIZE = {8: 9 * GB, 4: 5 * GB}
# Unified memory below which the 8-bit model (about 8.5 GB in use) does not fit comfortably.
MIN_RAM_8BIT = 15 * 2**30


# ----------------------------------------------------------------- this Mac
def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def ram_bytes():
    return int(sysctl("hw.memsize") or 0)


def default_bits():
    """8-bit when it fits, 4-bit on Macs with less than 16 GB of unified memory."""
    ram = ram_bytes()
    return 4 if ram and ram < MIN_RAM_8BIT else 8


def check():
    """Print a requirements report. Returns False if this Mac cannot run CellGemma."""
    ok = True
    chip = sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown chip"
    silicon = sys.platform == "darwin" and sysctl("hw.optional.arm64") == "1"
    print(f"  {'OK ' if silicon else 'NO '} Chip: {chip}" + ("" if silicon else " (an Apple silicon Mac, M1 or later, is required)"))
    ok &= silicon
    version = platform.mac_ver()[0]
    recent = bool(version) and int(version.split(".")[0]) >= 14
    print(f"  {'OK ' if recent else 'NO '} macOS {version or 'unknown'}" + ("" if recent else " (macOS 14 Sonoma or newer is required)"))
    ok &= recent
    ram = ram_bytes() / 2**30
    if ram >= 15:
        note = "the 8-bit model fits (recommended)"
    elif ram >= 7:
        note = "use the 4-bit model (exploration quality); close other apps while it runs"
    else:
        note = "too little memory"
        ok = False
    print(f"  {'OK ' if ram >= 7 else 'NO '} Memory: {ram:.0f} GB unified, {note}")
    free = shutil.disk_usage(ROOT).free / GB
    print(f"  {'OK ' if free >= 27 else '-- '} Disk: {free:.0f} GB free on this volume "
          "(a first-time setup needs about 27 GB, or 23 GB for the 4-bit model)")
    return ok


# ------------------------------------------------------------------- files
def model_paths(bits=None):
    """(helper files and source weights, converted MLX model, bits)."""
    bases = (ROOT / "models", Path.home() / "models")
    if bits is None:
        # Keep using a conversion that already exists before choosing by memory.
        found = [b for b in (8, 4) for p in bases if has_weights(p / f"cellgemma-mlx-{b}bit")]
        bits = found[0] if found else default_bits()
    name = f"cellgemma-mlx-{bits}bit"
    # Prefer a previously converted pair, then a source-only download, then the repository.
    base = next((p for n in (name, "cellgemma-e4b") for p in bases if (p / n).is_dir()), bases[0])
    helpers = Path(os.getenv("CELLGEMMA_MODEL_DIR") or base / "cellgemma-e4b")
    model = Path(os.getenv("CELLGEMMA_MLX_MODEL") or base / name)
    return helpers.expanduser().resolve(), model.expanduser().resolve(), bits


def data_dir():
    return Path(os.getenv("CELLGEMMA_DATA_DIR") or ROOT / "data").expanduser().resolve()


def busy_port():
    for port in (MLX_PORT, WEB_PORT):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, port))
            except OSError:
                return port
    return None


def has_files(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size for name in names)


def has_helpers(directory):
    return has_files(directory, ["controls_sample.json", "kg_sentences.json"]) and all(
        has_files(directory / "decoders" / name, ["config.json", "mean_delta_global.json", "model.safetensors"])
        for name in ("tahoe", "k562")
    )


def weight_shards(directory):
    """Names of the weight files a model folder's index lists (empty if unreadable)."""
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return ["model.safetensors"]
    try:
        data = json.loads(index.read_text())
        shards = sorted(set(data["weight_map"].values()))
        if all(Path(s).name == s for s in shards):
            return shards
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return []


def has_weights(directory):
    if not has_files(directory, ["config.json", "tokenizer.json", "tokenizer_config.json"]):
        return False
    shards = weight_shards(directory)
    if not shards or not has_files(directory, shards):
        return False
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return True
    try:
        total = json.loads(index.read_text())["metadata"]["total_size"]
        return sum((directory / s).stat().st_size for s in shards) >= total
    except (ValueError, KeyError, TypeError):
        return False


def venv_bin(tool):
    return ROOT / ".venv/bin" / tool


def has_dependencies():
    tools = ("python", "mlx_lm.server", "mlx_lm.convert", "uvicorn", "cellgemma")
    if not all(os.access(venv_bin(tool), os.X_OK) for tool in tools):
        return False
    probe = ("from importlib.util import find_spec; "
             "modules = ('cellgemma_kit','mlx_lm','fastapi','multipart','huggingface_hub','anndata','rdkit'); "
             "raise SystemExit(any(find_spec(m) is None for m in modules))")
    return subprocess.run([str(venv_bin("python")), "-c", probe], cwd=ROOT, capture_output=True).returncode == 0


def check_space(steps):
    # Count shared volumes once, including destinations that don't exist yet.
    volumes = {}
    for description, path, size in steps:
        print(f"  {description}\n      -> {path}")
        while not path.exists():
            path = path.parent
        device = path.stat().st_dev
        _, total = volumes.get(device, (path, 0))
        volumes[device] = (path, total + size)
    for path, required in volumes.values():
        free = shutil.disk_usage(path).free
        print(f"Volume containing {path}: {free / GB:.1f} GB free, {required / GB:g} GB required.", flush=True)
        if free < required:
            raise RuntimeError("Not enough disk space. Free some space, or set CELLGEMMA_MODEL_DIR and "
                               "CELLGEMMA_MLX_MODEL to folders on a volume with more room.")


def run(*args, **env):
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True, env={**os.environ, **env})


def run_uv(*args, **env):
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is not installed. Run ./setup.sh, which offers to install it.")
    run(uv, *args, UV_PROJECT_ENVIRONMENT=str(ROOT / ".venv"), **env)


# ------------------------------------------------------------------- setup
def setup(helpers, model, bits=8, yes=False):
    """Do whatever is missing: environment, download, conversion. Asks before starting."""
    venv = ROOT / ".venv"
    if helpers == model or helpers in model.parents or model in helpers.parents:
        raise RuntimeError("Use separate folders for the downloaded model and the converted MLX model.")
    convert = not has_weights(model)
    full_download = convert and not has_weights(helpers)
    pending = helpers / ".cellgemma_setup"
    download = full_download or not has_helpers(helpers) or pending.exists()
    install = not has_dependencies()
    if not (install or download or convert):
        return False

    steps = []
    if install:
        if venv.exists() and not (venv / "pyvenv.cfg").is_file():
            raise RuntimeError(f"Unrecognized environment at {venv}. Move it aside and retry.")
        steps.append((f"Install the Python {PYTHON} environment: MLX, web app, RDKit, AnnData (about 1 GB)", venv, ENV_SIZE))
    marker = helpers / ".cellgemma_revision"
    if download or convert:
        for file in (marker, pending):
            if file.exists() and file.read_text().strip() != TESTED_REVISION:
                raise RuntimeError(f"A different model revision is in {helpers}. Choose a new folder "
                                   "with CELLGEMMA_MODEL_DIR.")
    if download:
        if helpers.exists() and not (marker.is_file() or pending.is_file()) and any(helpers.iterdir()):
            raise RuntimeError(f"Refusing to download over unrecognized files in {helpers}. "
                               "Set CELLGEMMA_MODEL_DIR to a new folder.")
        kind = "model weights and helper files (15.6 GB)" if full_download else "helper files only (about 140 MB)"
        steps.append((f"Download google/cellgemma-e4b from Hugging Face: {kind}",
                      helpers, SOURCE_SIZE if full_download else HELPER_SIZE))
    if convert:
        if model.exists() and (not model.is_dir() or any(model.iterdir())):
            raise RuntimeError(f"Incomplete MLX model at {model}. Move it aside or set CELLGEMMA_MLX_MODEL.")
        size = "8.2 GB" if bits == 8 else "4.4 GB"
        steps.append((f"Convert the model to MLX {bits}-bit on this Mac ({size}, under a minute)", model, MLX_SIZE[bits]))

    print("CellGemma setup needs to:")
    check_space(steps)
    if bits == 4:
        print("Note: the 4-bit model is for exploration. Its gene rankings drift from the full-precision model.", flush=True)
    if not yes:
        if not sys.stdin.isatty():
            raise RuntimeError("Run this in a terminal to confirm setup, or add --yes.")
        if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
            raise RuntimeError("Setup declined. Nothing was installed or downloaded.")

    if install:
        fresh = not venv.exists()
        if fresh:
            run_uv("venv", "--python", PYTHON, str(venv))
        # New environments get the package versions this project was tested with.
        constraints = ["-c", CONSTRAINTS] if fresh else []
        run_uv("pip", "install", "--python", str(venv_bin("python")), *constraints, "-e", EXTRAS)
        if not has_dependencies():
            raise RuntimeError("Packages are still missing. Delete the .venv folder and run setup again.")
    if download:
        # Recognize a retry after a partial download without claiming it completed.
        helpers.mkdir(parents=True, exist_ok=True)
        if not pending.exists():
            pending.write_text(TESTED_REVISION)
        flags = [] if full_download else ["--helpers-only"]
        run(venv_bin("python"), "scripts/download_model.py", "--local-dir", helpers, *flags,
            HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        if not has_helpers(helpers) or (convert and not has_weights(helpers)):
            raise RuntimeError(f"Incomplete download in {helpers}. Run setup again to resume.")
        pending.unlink()
    if convert:
        # Publish only a complete conversion, on the same volume as the destination.
        model.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=model.parent, prefix=".cellgemma-") as tmp:
            staged = Path(tmp) / "mlx"
            run(venv_bin("python"), "scripts/convert_8bit_safe.py", "--hf-path", helpers, "--mlx-path", staged,
                "--q-bits", bits, "--q-group-size", "64", "--q-mode", "affine", "--dtype", "bfloat16",
                HF_HUB_OFFLINE="1")
            if not has_weights(staged):
                raise RuntimeError("Incomplete MLX conversion. Run setup again; the download is kept.")
            staged.rename(model)
    return True


def slim(helpers, model, yes=False):
    """Delete the full-precision weights once a converted model exists. Helper files stay."""
    if not has_weights(model):
        raise RuntimeError("No converted MLX model yet. Run setup first; the download is needed to convert.")
    files = [helpers / s for s in weight_shards(helpers) if (helpers / s).is_file()]
    if not files or not has_helpers(helpers):
        print("Nothing to remove.")
        return
    size = sum(f.stat().st_size for f in files) / GB
    print(f"This deletes the full-precision weights ({size:.1f} GB) from {helpers}:")
    for f in files:
        print(f"  {f.name}")
    print(f"The converted model in {model} and the helper files are kept, so the app keeps working.\n"
          "Converting to a different precision later would download the weights again.")
    if not yes:
        if not sys.stdin.isatty():
            raise RuntimeError("Run this in a terminal to confirm, or add --yes.")
        if input("Delete these files? [y/N] ").strip().lower() not in {"y", "yes"}:
            raise RuntimeError("Nothing was deleted.")
    for f in files:
        f.unlink()
    print(f"Removed {size:.1f} GB.")


# ------------------------------------------------------------ start and stop
def make_agent(directory, helpers, model):
    # A single launchd job owns both servers. When its supervisor exits, launchd tears
    # down the whole process group.
    run_dir = directory / "run"
    (run_dir / "hub").mkdir(parents=True, exist_ok=True)
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    log = str(directory / "logs" / "app.log")
    # Limits set in the shell that ran ./start.sh (CELLGEMMA_MAX_...) carry over to the app.
    limits = {k: v for k, v in os.environ.items() if k.startswith("CELLGEMMA_MAX_")}
    return {
        "Label": LABEL,
        "RunAtLoad": True,
        "WorkingDirectory": str(ROOT),
        "ProgramArguments": [str(venv_bin("python")), str(Path(__file__).resolve()), "_serve"],
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_CACHE": str(run_dir / "hub"),
            "NO_PROXY": HOST,
            "CELLGEMMA_MODEL_DIR": str(helpers),
            "CELLGEMMA_MLX_MODEL": str(model),
            "CELLGEMMA_DATA_DIR": str(directory),
            "CELLGEMMA_BACKEND": "mlx-server",
            "CELLGEMMA_SERVER_URL": f"http://{HOST}:{MLX_PORT}/v1",
            **limits,
        },
    }


def serve():
    os.umask(0o077)
    template = (ROOT / "service/cellgemma_chat_template.jinja").read_text()
    model = subprocess.Popen([
        venv_bin("mlx_lm.server"), "--host", HOST, "--port", str(MLX_PORT),
        "--allowed-origins", f"http://{HOST}:{MLX_PORT}", "--model", os.environ["CELLGEMMA_MLX_MODEL"],
        "--chat-template", template, "--prompt-cache-size", "0",
    ])
    web = subprocess.Popen([
        venv_bin("uvicorn"), "service.app.main:app", "--host", HOST, "--port", str(WEB_PORT),
    ])
    while model.poll() is None and web.poll() is None:
        time.sleep(1)
    raise RuntimeError("A CellGemma server exited.")


def get_json(port, path):
    conn = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def ready(model):
    try:
        info = get_json(WEB_PORT, "/v1/info")
        models = get_json(MLX_PORT, "/v1/models")["data"]
        return (info["service"] == "cellgemma" and info["mock_mode"] is False
                and info.get("backend") == "mlx-server" and any(m["id"] == str(model) for m in models))
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False


def loaded(target):
    return subprocess.run(["launchctl", "print", target], capture_output=True).returncode == 0


def stop(target):
    if loaded(target):
        subprocess.run(["launchctl", "bootout", target], check=True)
        deadline = time.monotonic() + 30
        # bootout can unregister the job just before the servers release their sockets.
        while loaded(target) or busy_port():
            if time.monotonic() >= deadline:
                raise RuntimeError("Shutdown timed out.")
            time.sleep(0.2)
    print("CellGemma stopped.")


def start(domain, target, open_browser, yes=False, bits=None):
    helpers, model, bits = model_paths(bits)
    if loaded(target):
        if not ready(model):
            raise RuntimeError("CellGemma is already running, but not from this folder with this model "
                               "(another copy of the project, or a different --bits). "
                               "Run ./stop.sh, then ./start.sh.")
        print("CellGemma is already running.")
    else:
        port = busy_port()
        if port:
            raise RuntimeError(f"Port {port} on {HOST} is in use by another program. Stop it and retry.")
        setup(helpers, model, bits, yes)
        directory = data_dir()
        directory.mkdir(parents=True, exist_ok=True)
        plist = directory / "run" / "app.plist"
        agent = make_agent(directory, helpers, model)
        plist.write_bytes(plistlib.dumps(agent))
        log = agent["StandardOutPath"]
        print(f"Starting the model and the web app (log: {log}) ...", flush=True)
        subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
        try:
            deadline = time.monotonic() + 180
            while not ready(model):
                if time.monotonic() >= deadline or not loaded(target):
                    raise RuntimeError(f"CellGemma failed to start. See {log}")
                time.sleep(1)
        except (Exception, KeyboardInterrupt):
            stop(target)
            raise
    print(f"CellGemma is running at {URL}\nStop it with ./stop.sh when you are done: the model stays in memory until then.")
    if open_browser:
        browser = os.environ.get("ASTROCYTOMA_BROWSER", "").strip()
        if not browser and (ROOT / ".env.local").is_file():
            for line in (ROOT / ".env.local").read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("ASTROCYTOMA_BROWSER="):
                    browser = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
        subprocess.run(["open", "-a", browser, URL] if browser else ["open", URL], check=True)


def status(target):
    helpers, model, bits = model_paths()
    running = loaded(target) and ready(model)
    print(f"App:           {'running at ' + URL if running else 'not running (./start.sh)'}")
    print(f"Environment:   {'ready' if has_dependencies() else 'missing (./setup.sh)'}")
    print(f"MLX model:     {model} ({'ready' if has_weights(model) else 'missing'}, {bits}-bit)")
    print(f"Helper files:  {helpers} ({'ready' if has_helpers(helpers) else 'missing'})")
    print(f"Full weights:  {'kept (./scripts/cellgemma_app.py slim reclaims 15.5 GB)' if has_weights(helpers) else 'removed'}")
    print(f"Results, logs: {data_dir()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("setup", "start", "stop", "status", "check", "slim"))
    parser.add_argument("--yes", action="store_true", help="Do not ask before installing, downloading or deleting")
    parser.add_argument("--no-open", action="store_true", help="start: do not open a browser")
    parser.add_argument("--bits", type=int, choices=(4, 8),
                        help="MLX precision. Default: 8-bit, or 4-bit on Macs with less than 16 GB of memory")
    args = parser.parse_args()
    if args.action == "check":
        sys.exit(0 if check() else 1)
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("This needs an Apple silicon Mac and a native (not Rosetta) terminal.")
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"
    if args.action == "stop":
        stop(target)
    elif args.action == "status":
        status(target)
    elif args.action == "slim":
        helpers, model, _ = model_paths(args.bits)
        slim(helpers, model, args.yes)
    elif args.action == "setup":
        print("Checking this Mac:")
        if not check():
            raise RuntimeError("This Mac does not meet the requirements above.")
        helpers, model, bits = model_paths(args.bits)
        changed = setup(helpers, model, bits, args.yes)
        print(("Setup complete." if changed else "Everything is already set up.") + " Start the app with ./start.sh")
    else:
        start(domain, target, not args.no_open, args.yes, args.bits)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["_serve"]:
            serve()
        else:
            main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"CellGemma: {exc}")
