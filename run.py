"""Start a local scoring service and run KnowEvo training or evaluation."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib import request

from KnowEvo.env import load_KnowEvo_dotenv


BACKENDS = {"solubility": "saprot", "stability": "rosetta"}
ROOT = Path(__file__).resolve().parent


def wait_for_scorer(server, port, backend):
    deadline = time.monotonic() + 1800
    while server.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                break
        except OSError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out starting {backend}")
            time.sleep(0.3)
    else:
        raise RuntimeError(f"{backend} exited during startup (status {server.returncode})")

    url = f"http://127.0.0.1:{port}"
    if backend == "saprot":
        probe = request.Request(url + "/health")
        expected_key = "adapter_model_id"
    else:
        probe = request.Request(url + "/predict", data=b'{"sequence":"ACDEFGHIKLMNPQRSTVWY"}',
                                headers={"Content-Type": "application/json"})
        expected_key = "stability_score"
    with request.urlopen(probe, timeout=max(1, deadline - time.monotonic())) as response:
        if expected_key not in json.load(response):
            raise RuntimeError(f"{backend} readiness check returned an unexpected response")


def stop(process, sig):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Training uses the bundled experiment data by default. Pass --dataset PATH for your own JSON file "
               "or --eval-every-revisions N to evaluate every N revisions. See python train.py --help for all training options.",
        allow_abbrev=False,
    )
    parser.add_argument("task", choices=BACKENDS)
    parser.add_argument("--provider", choices=("openai", "anthropic", "minimax"),
                        help="API used by the revision agent. Use openai for Chat Completions endpoints.")
    parser.add_argument("--model", help="Revision model ID accepted by your provider")
    parser.add_argument("--base-url", help="API base URL for the revision model")
    parser.add_argument("--api-key-env", metavar="VARIABLE", help="Environment variable containing the provider key")
    parser.add_argument("--api-key-header", metavar="HEADER", help="Authentication header required by your API gateway")
    args, flags = parser.parse_known_args()
    backend = BACKENDS[args.task]
    load_KnowEvo_dotenv()
    env = dict(os.environ, TASK_TYPE=args.task, REWARD_BACKEND=backend, KNOWEVO_DOTENV_PATH=os.devnull)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        if backend == "saprot":
            env["SAPROT_SERVER_URL"] = url
        else:
            env.update(SERVER_URL=url, SERVER_URLS=url)
        command = [sys.executable, "-m", "uvicorn", f"KnowEvo.backends.{backend}.server:app",
                   "--fd", str(sock.fileno())]
        server = subprocess.Popen(command, cwd=ROOT, env=env, pass_fds=(sock.fileno(),), start_new_session=True)
    try:
        wait_for_scorer(server, port, backend)
        options = {flag.partition("=")[0] for flag in flags}
        if not options.intersection({"--experiment-split", "--evaluate-run", "--dataset-size"}):
            flags.extend(["--experiment-split", "knowevo_checkpoint_evaluation"])
        revision_options = {
            "KNOWEVO_PROVIDER": args.provider, "KNOWEVO_MODEL": args.model,
            "KNOWEVO_BASE_URL": args.base_url, "KNOWEVO_API_KEY_ENV": args.api_key_env,
            "KNOWEVO_API_KEY_HEADER": args.api_key_header,
        }
        train_env = {**env, **{key: value for key, value in revision_options.items() if value is not None}}
        trainer = subprocess.Popen([sys.executable, str(ROOT / "train.py"), "--auto", *flags],
                                   env=train_env, start_new_session=True)
        try:
            while trainer.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"{backend} exited during training (status {server.returncode})")
                time.sleep(0.3)
            return trainer.returncode
        finally:
            stop(trainer, signal.SIGINT)
    finally:
        stop(server, signal.SIGTERM)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
