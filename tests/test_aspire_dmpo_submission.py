"""submission/aspire_dmpo/make_tree.py writes configs the competition CaP-X's strict schema accepts.

The tree below holds only the lines make_tree.py edits, as they read in geniac_prize_2026_code at the commit in
submission/aspire_dmpo/README.md; the image build checks the real files (agent.def).
"""

import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MAKE_TREE = REPO / "submission/aspire_dmpo/make_tree.py"
KNOWN = ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe", "two_arm_lift", "two_arm_handover"]

# Fields of geniac_prize_2026_code capx/submission/interfaces.py, plus what make_tree.py adds.
SUBMISSION_FIELDS = {
    "gateway_socket",
    "model",
    "server_url",
    "temperature",
    "max_tokens",
    "trials_per_task",
    "concurrency",
    "simulator_lanes",
    "output_dir",
    "task_filter",
    "task_map",
    "use_visual_feedback",
    "use_img_differencing",
    "use_video_differencing",
    "use_wrist_camera",
    "use_parallel_ensemble",
    "visual_differencing_model",
    "visual_differencing_server_url",
}
TASK_FIELDS = {
    "apis",
    "prompt",
    "multi_turn_prompt",
    "api_servers",
    "local_models",
    "record_video",
    "step_chunk",
    "r1pro",
    "use_parallel_ensemble",
}

INTERFACES = """\
class TaskRunConfig(BaseModel):
    record_video: bool = True
    step_chunk: int = STEP_CHUNK_DEFAULT
    r1pro: R1ProKnobs = Field(default_factory=R1ProKnobs)


class SubmissionConfig(BaseModel):
    server_url: ServerUrl
    temperature: float = 0.0
    max_tokens: int = 4096
"""
RUNNER = """\
def _build_launch_args(cfg, config_path):
    return LaunchArgs(
        visual_differencing_model=cfg.model,
        visual_differencing_model_server_url=cfg.server_url,
        temperature=cfg.temperature,
    )


def _build_config_dict(cfg, task_cfg, task_id, output_dir):
    return {
        "use_parallel_ensemble": cfg.use_parallel_ensemble,
    }
"""


def _make_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "tree"
    (tree / "capx/submission").mkdir(parents=True)
    (tree / "capx/integrations/franka").mkdir(parents=True)
    (tree / "env_configs/gateway").mkdir(parents=True)
    (tree / "capx/submission/interfaces.py").write_text(INTERFACES)
    (tree / "capx/submission/runner.py").write_text(RUNNER)
    skills = tmp_path / "integrations/franka"
    skills.mkdir(parents=True)
    for name in ("libero_reduced.py", "libero_reduced_skill_library.py"):
        (skills / name).write_text("from aspire.sim.cap.integrations.base_api import ApiBase\n")
    subprocess.run(
        [sys.executable, str(MAKE_TREE), str(tree), str(REPO / "configs/capx/aspire"), str(tmp_path / "integrations")],
        check=True,
    )
    return tree


def test_runner_config_fits_the_schema(tmp_path):
    gateway = _make_tree(tmp_path) / "env_configs/gateway"
    runner = yaml.safe_load((gateway / "runner.yaml").read_text())
    assert set(runner) <= SUBMISSION_FIELDS
    assert runner["server_url"].startswith("http+unix://")
    assert runner["visual_differencing_server_url"].startswith("http+unix://")
    assert runner["simulator_lanes"] == {"behavior": 4}
    assert [e["task_id"] for e in runner["task_map"]] == KNOWN
    for entry in runner["task_map"]:
        assert (gateway / entry["config"]).is_file()


def test_task_configs_fit_the_schema(tmp_path):
    gateway = _make_tree(tmp_path) / "env_configs/gateway"
    configs = sorted(p for p in gateway.glob("*.yaml") if p.name != "runner.yaml")
    assert len(configs) == 11
    for path in configs:
        task = yaml.safe_load(path.read_text())
        assert set(task) <= TASK_FIELDS, path.name
        for server in task["api_servers"]:
            assert "socket" in server and "port" not in server and "host" not in server, path.name
        placeholders = task["prompt"].count("{task_instruction}")
        assert placeholders == (0 if path.name.startswith("aspire_") else 1), path.name


def test_edits_land(tmp_path):
    tree = _make_tree(tmp_path)
    interfaces = (tree / "capx/submission/interfaces.py").read_text()
    runner = (tree / "capx/submission/runner.py").read_text()
    assert "use_parallel_ensemble: bool | None = None" in interfaces
    assert "visual_differencing_server_url: ServerUrl | None = None" in interfaces
    assert "cfg.visual_differencing_server_url or cfg.server_url" in runner
    assert "if task_cfg.use_parallel_ensemble is None" in runner
    skill = (tree / "capx/integrations/franka/libero_reduced.py").read_text()
    assert "aspire.sim.cap" not in skill and "capx.integrations.base_api" in skill
