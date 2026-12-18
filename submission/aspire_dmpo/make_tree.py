"""Lay the ASPIRE v0.1 DMPO agent over a clean export of the competition CaP-X: prompts, skills, runner settings.

    python make_tree.py <capx tree> <configs/capx/aspire> <ASPIRE tree>/aspire/sim/cap/integrations

The task configs come from this repository's ``configs/capx/aspire/`` (ASPIRE's traced task configs) and the LIBERO
skill library from an ASPIRE checkout set up by ``patches/aspire/setup.sh`` (f4c8939 plus
``aspire-f4c8939-local-changes.patch``). Both reproduce the files of the v0.1 image byte for byte.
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

# --- served models the loop may send images to ----------------------------------------
client = tree / "capx/llm/client.py"
text = client.read_text()
anchor = 'VLM_MODELS = [\n    "Qwen/Qwen3.6-27B",\n'
assert anchor in text
client.write_text(text.replace(anchor, anchor + '    "Qwen/Qwen3.8-27B",\n    "allenai/Molmo2-8B",\n'))

# --- separate scene-description server, reasoning effort, per-task ensemble -----------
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
    "    visual_differencing_server_url: str | None = None\n"
    '    reasoning_effort: str = "medium"\n' + a,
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
    "        temperature=cfg.temperature,\n"
    "        reasoning_effort=cfg.reasoning_effort,\n",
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
SERVERS = [
    {"_target_": "capx.serving.launch_sam3_server.main", "device": "cuda", "port": 8114, "host": "127.0.0.1"},
    {"_target_": "capx.serving.launch_contact_graspnet_server.main", "port": 8115, "host": "127.0.0.1"},
    {
        "_target_": "capx.serving.launch_pyroki_server.main",
        "port": 8116,
        "host": "127.0.0.1",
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


G = "env_configs/gateway/"
task_config(cfg_src / "libero/libero_goal_drawer.yaml", "franka_libero.yaml", False)
task_config(cfg_src / "robosuite/cube_lifting.yaml", "franka_robosuite.yaml", True)
task_config(cfg_src / "robosuite/two_arm_lift.yaml", "franka_two_arm_lift.yaml", True)
task_config(cfg_src / "robosuite/two_arm_handover.yaml", "franka_two_arm_handover.yaml", True)
# The seven known tasks keep the goal text they were trained on: the gateway's shorter
# instruction drops details such as the handover height limit.
KNOWN = ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe", "two_arm_lift", "two_arm_handover"]
for task in KNOWN:
    task_config(cfg_src / f"robosuite/{task}.yaml", f"aspire_{task}.yaml", True, keep_goal=True)

runner_cfg = {
    "gateway_host": "gateway",
    "gateway_port": 8000,
    "model": "dmpo-all",
    "server_url": "http://127.0.0.1:8111/v1/chat/completions",
    "visual_differencing_model": "Qwen/Qwen3.8-27B",
    "visual_differencing_server_url": "http://127.0.0.1:8110/v1/chat/completions",
    "temperature": 1.0,
    "max_tokens": 12288,
    "reasoning_effort": "low",
    "concurrency": 8,
    "output_dir": "outputs/gateway_submission",
    "use_visual_feedback": False,
    "use_img_differencing": True,
    "use_video_differencing": False,
    "use_wrist_camera": False,
    "use_parallel_ensemble": False,
    "task_map": [{"task_id": t, "config": G + f"aspire_{t}.yaml"} for t in KNOWN],
}
(tree / "env_configs/gateway/runner.yaml").write_text(yaml.safe_dump(runner_cfg, sort_keys=False))
