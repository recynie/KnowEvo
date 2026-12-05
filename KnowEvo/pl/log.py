import logging.config as logging_cfg
import os
from ..toml_compat import load

def setup_logging(toml_path, log_file=None):
    with open(toml_path, 'rb') as f:
        cfg = load(f)
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        if "handlers" in cfg and "file" in cfg["handlers"]:
            cfg["handlers"]["file"]["filename"] = log_file
            print(f'log file redirected to {log_file}')
        else:
            print(f"Could not set log file to {log_file}, 'file' handler not found.")

    if isinstance(cfg.get("loggers"), list):
        loggers_dict = {}
        for l in cfg["loggers"]:
            name = l.get("qualname")
            loggers_dict[name] = l
        cfg["loggers"] = loggers_dict
    logging_cfg.dictConfig(cfg)
