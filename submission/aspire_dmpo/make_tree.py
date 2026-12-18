"""Lay the ASPIRE DMPO agent over a clean export of the competition CaP-X: prompts, skills, runner settings.

    python make_tree.py <capx tree> <configs/capx/aspire> <ASPIRE tree>/aspire/sim/cap/integrations

The task configs come from this repository's ``configs/capx/aspire/`` (ASPIRE's traced task configs) and the LIBERO
skill library from an ASPIRE checkout set up by ``patches/aspire/setup.sh`` (f4c8939 plus
``aspire-f4c8939-local-changes.patch``). Both reproduce the files of the v0.1 image byte for byte.

v0.2 targets geniac_prize_2026_code main (README.md): the model servers and the perception servers listen on Unix
sockets, the runner config is a strict schema, and BEHAVIOR runs at most four trials at once.
"""

import pathlib
import re
import sys

import yaml

tree, cfg_src, int_src = map(pathlib.Path, sys.argv[1:4])

# --- the v0.1 skill library and its prompt text ---------------------------------------
for name in ("libero_reduced.py", "libero_reduced_skill_library.py"):
    text = (int_src / "franka" / name).read_text().replace("aspire.sim.cap", "capx")
    (tree / "capx/integrations/franka" / name).write_text(text)

# --- separate scene-description server, per-task ensemble ---------------------------
# v0.1 also added Qwen3.8-27B and Molmo2-8B to VLM_MODELS and a reasoning_effort field. Neither does anything on
# this CaP-X: trials no longer read VLM_MODELS, and reasoning_effort is only sent to GPT models
# (capx/llm/client.py), so v0.1 never sent it either.
interfaces = tree / "capx/submission/interfaces.py"
text = interfaces.read_text()
a = "    record_video: bool = True\n    step_chunk: int = STEP_CHUNK_DEFAULT\n"
assert a in text
text = text.replace(a, a + "    use_parallel_ensemble: bool | None = None\n")
a = "    temperature: float = 0.0\n    max_tokens: int = 4096\n"
assert a in text
text = text.replace(
    a,
    "    visual_differencing_model: str | None = None\n"
    "    visual_differencing_server_url: ServerUrl | None = None\n" + a,
)
interfaces.write_text(text)

runner = tree / "capx/submission/runner.py"
text = runner.read_text()
a = (
    "        visual_differencing_model=cfg.model,\n"
    "        visual_differencing_model_server_url=cfg.server_url,\n"
    "        temperature=cfg.temperature,\n"
)
assert a in text
text = text.replace(
    a,
    "        visual_differencing_model=cfg.visual_differencing_model or cfg.model,\n"
    "        visual_differencing_model_server_url=cfg.visual_differencing_server_url or cfg.server_url,\n"
    "        temperature=cfg.temperature,\n",
)
a = '        "use_parallel_ensemble": cfg.use_parallel_ensemble,\n'
assert a in text
text = text.replace(
    a,
    '        "use_parallel_ensemble": (\n'
    "            cfg.use_parallel_ensemble\n"
    "            if task_cfg.use_parallel_ensemble is None\n"
    "            else task_cfg.use_parallel_ensemble\n"
    "        ),\n",
)
runner.write_text(text)

# --- task configs: the v0.1 prompts, with the gateway's instruction as the goal --------
# The servers listen on Unix sockets in CAPX_SOCKET_DIR (capx/serving/api_servers.py); v0.1 used TCP ports 8114-8116.
SERVERS = [
    {"_target_": "capx.serving.launch_sam3_server.main", "device": "cuda", "socket": "sam3.sock"},
    {"_target_": "capx.serving.launch_contact_graspnet_server.main", "socket": "graspnet.sock"},
    {
        "_target_": "capx.serving.launch_pyroki_server.main",
        "socket": "pyroki.sock",
        "robot": "panda_description",
        "target_link": "panda_hand",
    },
]


def task_config(src, out, ensemble, keep_goal=False):
    env = yaml.safe_load(src.read_text())["env"]["cfg"]
    prompt = env["prompt"]
    if not keep_goal:
        prompt = re.sub(r"(?m)^Goal: .*$", "Goal: {task_instruction}", prompt, count=1)
        assert prompt.count("{task_instruction}") == 1, src
    doc = {
        "apis": [a.removesuffix("Traced") for a in env["apis"]],
        "prompt": prompt,
        "multi_turn_prompt": env["multi_turn_prompt"],
        "api_servers": SERVERS,
        "record_video": True,
        "use_parallel_ensemble": ensemble,
    }
    (tree / "env_configs/gateway" / out).write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=10**6)
    )


task_config(cfg_src / "libero/libero_goal_drawer.yaml", "franka_libero.yaml", False)
task_config(cfg_src / "robosuite/cube_lifting.yaml", "franka_robosuite.yaml", True)
task_config(cfg_src / "robosuite/two_arm_lift.yaml", "franka_two_arm_lift.yaml", True)
task_config(cfg_src / "robosuite/two_arm_handover.yaml", "franka_two_arm_handover.yaml", True)
# The seven known tasks keep the goal text they were trained on: the gateway's shorter
# instruction drops details such as the handover height limit. The runner picks a task_map entry only for the exact
# task_id, as in v0.1, so packs whose ids carry a variant suffix (cube_stack__object_position_shift) use the
# fallback configs above with the gateway's instruction.
KNOWN = ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe", "two_arm_lift", "two_arm_handover"]
for task in KNOWN:
    task_config(cfg_src / f"robosuite/{task}.yaml", f"aspire_{task}.yaml", True, keep_goal=True)

runner_cfg = {
    "model": "dmpo-all",
    "server_url": "http+unix://code.sock/v1/chat/completions",
    "visual_differencing_model": "Qwen/Qwen3.8-27B",
    "visual_differencing_server_url": "http+unix://vdm.sock/v1/chat/completions",
    "temperature": 1.0,
    "max_tokens": 12288,
    "concurrency": 8,
    # The rulebook's cap on BEHAVIOR trials at once; v0.1 ran up to eight, and the trials left waiting were voided.
    "simulator_lanes": {"behavior": 4},
    "output_dir": "outputs/gateway_submission",
    "use_visual_feedback": False,
    "use_img_differencing": True,
    "use_video_differencing": False,
    "use_wrist_camera": False,
    "use_parallel_ensemble": False,
    # Resolved against this file's directory.
    "task_map": [{"task_id": t, "config": f"aspire_{t}.yaml"} for t in KNOWN],
}
(tree / "env_configs/gateway/runner.yaml").write_text(yaml.safe_dump(runner_cfg, sort_keys=False))
