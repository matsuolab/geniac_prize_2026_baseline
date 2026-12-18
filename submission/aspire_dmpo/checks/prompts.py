"""Print the first request each task config gives the model, so two images can be compared.

    singularity exec --containall <image.sif> python /path/to/prompts.py > prompts.json

The request is the whole message list the code env starts a trial from (system and user turns), before the
gateway's instruction is put in. Images are reduced to their type and length; text is kept exactly. Runs without a
gateway or GPU: the shim gets a stand-in client, and the API classes only build their clients.
"""

import json
import sys
from pathlib import Path
from unittest import mock

from capx.submission.code_env import build_code_env
from capx.submission.interfaces import load_task_run_config
from capx.submission.shims import BimanualFrankaGatewayShim, FrankaGatewayShim

GATEWAY = Path("/workspace/capx/env_configs/gateway")
CONFIGS = {
    "franka_libero.yaml": (FrankaGatewayShim, ["agentview", "robot0_eye_in_hand"]),
    "franka_robosuite.yaml": (FrankaGatewayShim, ["robot0_robotview"]),
    "franka_two_arm_lift.yaml": (BimanualFrankaGatewayShim, ["agentview"]),
    "franka_two_arm_handover.yaml": (BimanualFrankaGatewayShim, ["agentview"]),
}
for task in ("cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe"):
    CONFIGS[f"aspire_{task}.yaml"] = (FrankaGatewayShim, ["robot0_robotview"])
for task in ("two_arm_lift", "two_arm_handover"):
    CONFIGS[f"aspire_{task}.yaml"] = (BimanualFrankaGatewayShim, ["agentview"])


def reduce(content):
    if isinstance(content, str):
        return content
    out = []
    for part in content:
        if part.get("type") == "text":
            out.append({"type": "text", "text": part["text"]})
        else:
            url = (part.get("image_url") or {}).get("url", "")
            out.append({"type": part.get("type"), "length": len(url)})
    return out


report = {}
for name, (shim_cls, cameras) in CONFIGS.items():
    task = load_task_run_config(str(GATEWAY / name))
    shim = shim_cls(mock.MagicMock(), name.removesuffix(".yaml"), camera_names=cameras, step_chunk=task.step_chunk)
    env = build_code_env(shim, task)
    report[name] = {
        "apis": task.apis,
        "use_parallel_ensemble": getattr(task, "use_parallel_ensemble", None),
        "multi_turn_prompt": task.multi_turn_prompt,
        "messages": [{"role": m["role"], "content": reduce(m["content"])} for m in env._full_prompt],
    }
json.dump(report, sys.stdout, indent=1, ensure_ascii=False, sort_keys=True)
