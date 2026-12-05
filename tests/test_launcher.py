import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from urllib.parse import urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("task", "backend", "flags"), [
    ("solubility", "saprot", ["--dataset", "examples.json", "--eval-every-revisions", "5"]),
    ("stability", "rosetta", ["--dataset", "examples.json", "--evaluate-run", "saved"]),
])
def test_launcher_starts_ready_service_and_forwards_options(tmp_path, task, backend, flags):
    shutil.copy(ROOT / "run.py", tmp_path)
    service = tmp_path / "KnowEvo" / "backends" / backend
    service.mkdir(parents=True)
    for package in (service, service.parent, service.parent.parent):
        (package / "__init__.py").touch()
    shutil.copy(ROOT / "KnowEvo" / "env.py", service.parent.parent)
    (service / "server.py").write_text(
        "from fastapi import FastAPI\n"
        "from pathlib import Path\n"
        "app = FastAPI()\n"
        "@app.get('/health')\ndef health():\n"
        "    Path('ready').touch()\n    return {'adapter_model_id': 'test'}\n"
        "@app.post('/predict')\ndef predict():\n"
        "    Path('ready').touch()\n    return {'stability_score': 0.5}\n"
    )
    (tmp_path / "train.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "assert Path('ready').exists()\n"
        "assert os.environ['KNOWEVO_PROVIDER'] == 'openai'\n"
        "assert os.environ['KNOWEVO_MODEL'] == 'fixture-model'\n"
        "assert os.environ['KNOWEVO_BASE_URL'] == 'http://localhost:1234/v1'\n"
        "assert os.environ['KNOWEVO_API_KEY_ENV'] == 'MY_SERVICE_KEY'\n"
        "variable = 'SAPROT_SERVER_URL' if os.environ['TASK_TYPE'] == 'solubility' else 'SERVER_URL'\n"
        "Path('called.json').write_text(json.dumps([os.environ[variable], sys.argv[1:]]))\n"
        "sys.exit(3)\n"
    )
    proc = subprocess.run([sys.executable, "run.py", task, "--provider", "openai", "--model", "fixture-model",
                           "--base-url", "http://localhost:1234/v1", "--api-key-env", "MY_SERVICE_KEY", *flags], cwd=tmp_path,
                          env={**os.environ, "KNOWEVO_DOTENV_PATH": os.devnull},
                          timeout=30, capture_output=True, text=True)
    assert proc.returncode == 3, proc.stderr
    url, arguments = json.loads((tmp_path / "called.json").read_text())
    expected = ["--auto", *flags]
    if "--evaluate-run" not in flags:
        expected.extend(["--experiment-split", "knowevo_checkpoint_evaluation"])
    assert arguments == expected
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", urlsplit(url).port), timeout=2)
