"""
Serve a merged Qwen2.5-VL regression policy over a REST API.
"""

import json
import logging
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

import draccus
import json_numpy
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.robot.qwen25_regression_utils import get_qwen25_policy
from prismatic.util import QWEN25_VL_3B_REGRESSION_FAMILY

json_numpy.patch()


class Qwen25RegressionServer:
    def __init__(self, checkpoint_path: Union[str, Path]) -> None:
        cfg = type(
            "Cfg",
            (),
            {
                "model_family": QWEN25_VL_3B_REGRESSION_FAMILY,
                "pretrained_checkpoint": str(checkpoint_path),
                "load_in_8bit": False,
                "load_in_4bit": False,
            },
        )
        self.policy = get_qwen25_policy(cfg)

    def predict_action(self, payload: Dict[str, Any]) -> JSONResponse:
        try:
            if "encoded" in payload:
                payload = json.loads(payload["encoded"])
            action = self.policy.predict_action(
                image=payload["image"],
                instruction=payload["instruction"],
                unnorm_key=payload.get("unnorm_key"),
            )
            return JSONResponse(action.tolist())
        except Exception:  # noqa: BLE001
            logging.error(traceback.format_exc())
            return JSONResponse({"error": "invalid_request"}, status_code=400)

    def run(self, host: str, port: int) -> None:
        app = FastAPI()
        app.post("/act")(self.predict_action)
        uvicorn.run(app, host=host, port=port)


@dataclass
class DeployQwen25Config:
    checkpoint_path: Union[str, Path]
    host: str = "0.0.0.0"
    port: int = 8000


@draccus.wrap()
def deploy(cfg: DeployQwen25Config) -> None:
    server = Qwen25RegressionServer(cfg.checkpoint_path)
    server.run(cfg.host, cfg.port)


if __name__ == "__main__":
    deploy()
