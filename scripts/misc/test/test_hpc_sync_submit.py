"""`hpc/sync submit` carries sbatch overrides and environment variables to RAL, logged.

Every likelihood-lifecycle phase-4 timing resubmit needed a 24 h `--time`, `--no-requeue`
and `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`, and `hpc/sync submit` could pass none of
them, so each went through a raw `sbatch` under a scheduler-guard exception
(autolens_inference#71). These tests run the real script against a stub `ssh`, which runs
the remote command in a local bash, and a stub `sbatch`, which records the arguments and
the environment it was given. So they check what reaches sbatch on the far side of the
quoting, not what the script meant to send.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
SYNC = REPO_ROOT / "hpc" / "sync"

SCRIPT = "submit_p4_validation_mge_hst_jax_cpu_dense"
EIGEN = "--xla_cpu_multi_thread_eigen=false"
CPU_ONLY = False  # act refuses CPU stages on gpu partitions; GPU stages may use them

_SSH = """#!/bin/bash
# Stub ssh: drop the host, run the remote command line in a fresh local shell, as sshd does.
shift
printf '%s\\n' "$*" >> "$STUB_LOG_DIR/ssh_calls"
exec bash -c "$*"
"""

_SBATCH = """#!/bin/bash
# Stub sbatch: record where it ran, its argv and the variables under test. The variables
# are read here, in bash: a Python environment may set XLA_FLAGS itself at startup.
STUB_XLA_FLAGS="${XLA_FLAGS-<unset>}" STUB_SPACED="${SPACED-<unset>}" python3 - "$@" <<'PY'
import json, os, sys
def seen(name):
    value = os.environ[name]
    return None if value == "<unset>" else value
with open(os.path.join(os.environ["STUB_LOG_DIR"], "sbatch_calls"), "a") as f:
    f.write(json.dumps({
        "cwd": os.getcwd(),
        "argv": sys.argv[1:],
        "XLA_FLAGS": seen("STUB_XLA_FLAGS"),
        "SPACED": seen("STUB_SPACED"),
    }) + "\\n")
PY
echo "Submitted batch job 414999"
exit "${STUB_SBATCH_EXIT:-0}"
"""


def _executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def rig(tmp_path):
    """A laptop project with no sync.conf, a fake RAL checkout, and stubs on PATH."""
    laptop = tmp_path / "laptop" / "autolens_inference"
    (laptop / "hpc").mkdir(parents=True)
    shutil.copy(SYNC, laptop / "hpc" / "sync")

    hpc_base = tmp_path / "ral"
    remote_root = hpc_base / "autolens_inference"
    for kind in ("cpu", "gpu"):
        (remote_root / "hpc" / f"batch_{kind}").mkdir(parents=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(bin_dir / "ssh", _SSH)
    _executable(bin_dir / "sbatch", _SBATCH)
    _executable(
        bin_dir / "scancel", '#!/bin/bash\necho "scancel $*" >> "$STUB_LOG_DIR/scancel_calls"\n'
    )

    logs = tmp_path / "stub_logs"
    logs.mkdir()

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "HPC_HOST": "ral_stub",
        "HPC_BASE": str(hpc_base),
        "STUB_LOG_DIR": str(logs),
    }

    def run(*args, extra_env=None):
        return subprocess.run(
            ["bash", str(laptop / "hpc" / "sync"), *args],
            env={**env, **(extra_env or {})},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def sbatch_calls():
        f = logs / "sbatch_calls"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []

    def ssh_calls():
        f = logs / "ssh_calls"
        return f.read_text().splitlines() if f.exists() else []

    def actions(campaign="adhoc"):
        f = remote_root / "campaign" / campaign / "actions.log"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []

    run.sbatch_calls = sbatch_calls
    run.ssh_calls = ssh_calls
    run.actions = actions
    run.remote_root = remote_root
    run.laptop = laptop
    run.logs = logs
    return run


def test_phase4_resubmit_reaches_sbatch_with_time_requeue_and_eigen_flag(rig):
    result = rig(
        "submit",
        "--cpu",
        "--campaign",
        "p4_validation",
        "--time",
        "24:00:00",
        "--no-requeue",
        "--env",
        f"XLA_FLAGS={EIGEN}",
        SCRIPT,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    (call,) = rig.sbatch_calls()
    assert call["argv"] == ["--time=24:00:00", "--no-requeue", SCRIPT]
    assert call["XLA_FLAGS"] == EIGEN
    # Relative `#SBATCH -o/-e` paths need sbatch to run beside the submit scripts.
    assert Path(call["cwd"]) == rig.remote_root / "hpc" / "batch_cpu"

    (line,) = rig.actions("p4_validation")
    assert line["campaign"] == "p4_validation"
    assert line["action"] == "submit"
    assert line["args"] == [
        "--cpu",
        "--time=24:00:00",
        "--no-requeue",
        f"--env=XLA_FLAGS={EIGEN}",
        SCRIPT,
    ]
    assert line["exit"] == 0
    assert line["utc"].endswith("Z") and line["user"]
    assert '"action": "submit"' in result.stdout  # the line is printed, too


def test_equals_forms_mem_array_dependency_and_gpu_default(rig):
    result = rig(
        "submit",
        "--mem=64gb",
        "--array=0-11%6",
        "--dependency=afterok:414392",
        "--time=1-00:00:00",
        "submit_hst_cleanslate_mass_samplers_jax_gpu_dense",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["argv"] == [
        "--mem=64gb",
        "--array=0-11%6",
        "--dependency=afterok:414392",
        "--time=1-00:00:00",
        "submit_hst_cleanslate_mass_samplers_jax_gpu_dense",
    ]
    assert Path(call["cwd"]) == rig.remote_root / "hpc" / "batch_gpu"
    assert call["XLA_FLAGS"] is None
    (line,) = rig.actions()  # no --campaign, no $CAMPAIGN: adhoc
    assert line["args"][0] == "--gpu"


def test_env_value_with_spaces_and_quotes_arrives_intact(rig):
    value = """--a=1 --b="two words" it's $HOME"""
    result = rig("submit", "--cpu", "--env", f"SPACED={value}", SCRIPT)
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["SPACED"] == value
    (line,) = rig.actions()
    assert line["args"][1] == f"--env=SPACED={value}"


def test_campaign_from_environment(rig):
    result = rig("submit", "--cpu", SCRIPT, extra_env={"CAMPAIGN": "lifecycle_p4"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(rig.actions("lifecycle_p4")) == 1


@pytest.mark.parametrize("name", ["..", ".", "../escape"])
def test_dot_campaign_from_environment_is_refused(rig, name):
    for args in (["submit", "--cpu", SCRIPT], ["cancel", "12345"]):
        result = rig(*args, extra_env={"CAMPAIGN": name})
        assert result.returncode != 0
    assert rig.ssh_calls() == [] and rig.sbatch_calls() == []


def test_a_failed_sbatch_is_logged_with_its_exit_code(rig):
    result = rig("submit", "--cpu", SCRIPT, extra_env={"STUB_SBATCH_EXIT": "1"})
    assert result.returncode != 0
    (line,) = rig.actions()
    assert line["exit"] == 1


def test_unwritable_log_submits_nothing(rig):
    log_dir = rig.remote_root / "campaign" / "adhoc"
    log_dir.mkdir(parents=True)
    (log_dir / "actions.log").mkdir()  # a directory where the log should be: not writable as a file
    result = rig("submit", "--cpu", SCRIPT)
    assert result.returncode != 0
    assert "nothing was done" in result.stderr
    assert rig.sbatch_calls() == []


def test_dry_run_touches_nothing(rig):
    result = rig(
        "submit",
        "--cpu",
        "--dry-run",
        "--time",
        "24:00:00",
        "--no-requeue",
        "--env",
        f"XLA_FLAGS={EIGEN}",
        SCRIPT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert rig.ssh_calls() == []
    assert rig.sbatch_calls() == []
    assert "sbatch --time=24:00:00 --no-requeue" in result.stdout
    assert "export XLA_FLAGS=" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--partition", "gpu"],  # not on the allow-list
        ["--export=ALL,X=1"],  # not on the allow-list
        ["--time", "24h"],
        ["--time", "24:00:00;id"],
        ["--mem", "64gb $(id)"],
        ["--array", "a-b"],
        ["--dependency", "afterok:1;id"],
        ["--env", "1BAD=x"],
        ["--env", "NOEQUALS"],
        ["--env", "X=line1\nline2"],
        ["--env", "SBATCH_PARTITION=gpu"],  # sbatch reads it as --partition
        ["--env", "SBATCH_EXPORT=NONE"],
        ["--env", "SLURM_TIMELIMIT=99:00:00"],
        ["--env", "LD_PRELOAD=/tmp/x.so"],
        ["--env", "PATH=/tmp"],
        ["--campaign", "../escape"],
        ["--campaign", ".."],  # would log to the project root
        ["--campaign", "."],
        ["--campaign", ".hidden"],
        ["--time"],  # missing value
        ["other_script"],  # a second script
    ],
)
def test_refused_before_anything_runs(rig, args):
    result = rig("submit", "--cpu", SCRIPT, *args)
    assert result.returncode != 0
    assert "submit:" in result.stderr
    assert rig.ssh_calls() == []


def test_script_name_must_be_a_plain_name(rig):
    result = rig("submit", "--cpu", "../../etc/passwd")
    assert result.returncode != 0
    assert rig.ssh_calls() == []


def test_cancel_is_logged(rig):
    result = rig("cancel", "414392")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (rig.logs / "scancel_calls").read_text().strip() == "scancel 414392"
    (line,) = rig.actions()
    assert line["action"] == "cancel" and line["args"] == ["414392"] and line["exit"] == 0


def test_cancel_refuses_a_non_job_id(rig):
    result = rig("cancel", "414392;id")
    assert result.returncode != 0
    assert rig.ssh_calls() == []


def test_a_failed_log_append_after_sbatch_is_an_error(rig):
    """The pre-check passes, the append fails (here: /dev/full), and the submit must not exit 0."""
    log_dir = rig.remote_root / "campaign" / "adhoc"
    log_dir.mkdir(parents=True)
    (log_dir / "actions.log").symlink_to("/dev/full")
    result = rig("submit", "--cpu", SCRIPT)
    assert len(rig.sbatch_calls()) == 1
    assert result.returncode == 3
    assert "could not be appended" in result.stderr


def test_a_broken_python_stops_the_submit_before_ssh(rig, tmp_path):
    broken = tmp_path / "broken_bin"
    broken.mkdir()
    _executable(broken / "python3", "#!/bin/bash\nexit 1\n")
    path = f"{broken}{os.pathsep}{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"
    result = rig("submit", "--cpu", SCRIPT, extra_env={"PATH": path})
    assert result.returncode != 0
    assert "action-log line" in result.stderr
    assert rig.ssh_calls() == []


# ---------------------------------------------------------------------------
# `hpc/sync act submit <campaign.yaml>`: a campaign's stages, linted on the laptop, one
# actions.log line per act (a dry run included), CPU stages kept off the GPU partition.
# ---------------------------------------------------------------------------

ACT_KEYS = {"utc", "user", "campaign", "action", "args", "exit"}

GPU_STAGE = """\
  a100:
    script: batch_gpu/submit_gpu_x
    partition: gpu
    resources: {cpus: 4, mem: 16G, time: "06:00:00", array: "0-9", throttle: 2, gres: "gpu:1"}
"""

CPU_STAGE = """\
  cpu:
    script: hpc/batch_cpu/submit_cpu_y
    partition: ral
    resources: {cpus: 8, array: "0-3"}
"""


def _campaign(rig, body, name="packet"):
    """Write hpc/<name>.yaml in the laptop project; return its project-relative path."""
    path = rig.laptop / "hpc" / f"{name}.yaml"
    path.write_text(body)
    return f"hpc/{name}.yaml"


def _cpu_campaign(rig):
    return _campaign(rig, "campaign: packet_cpu\nstages:\n" + CPU_STAGE)


def _act_lines(rig, campaign):
    return rig.actions(campaign)


def test_act_dry_run_logs_exactly_one_line_and_runs_no_sbatch(rig):
    f = _cpu_campaign(rig)
    result = rig("act", "submit", f, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert rig.sbatch_calls() == []
    (line,) = _act_lines(rig, "packet_cpu")
    assert set(line) == ACT_KEYS
    assert line["action"] == "submit" and line["campaign"] == "packet_cpu"
    assert line["args"] == ["--dry-run"] and line["exit"] == 0
    assert line["utc"].endswith("Z") and line["user"]
    assert "dry run, not submitted: stage cpu" in result.stdout
    assert "sbatch --partition=ral --cpus-per-task=8 --array=0-3 submit_cpu_y" in result.stdout


def test_act_submit_runs_sbatch_with_the_stage_argv_and_logs_its_exit(rig):
    f = _cpu_campaign(rig)
    result = rig("act", "submit", f)
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["argv"] == ["--partition=ral", "--cpus-per-task=8", "--array=0-3", "submit_cpu_y"]
    assert Path(call["cwd"]) == rig.remote_root / "hpc" / "batch_cpu"
    (line,) = _act_lines(rig, "packet_cpu")
    assert line["args"] == [] and line["exit"] == 0


def test_act_failed_sbatch_is_logged_with_its_exit(rig):
    f = _cpu_campaign(rig)
    result = rig("act", "submit", f, extra_env={"STUB_SBATCH_EXIT": "1"})
    assert result.returncode != 0
    (line,) = _act_lines(rig, "packet_cpu")
    assert line["exit"] == 1


def test_act_stage_and_indices_are_honoured(rig):
    body = (
        "campaign: packet_two\nstages:\n"
        + CPU_STAGE
        + CPU_STAGE.replace("  cpu:", "  cpu2:")
        .replace("submit_cpu_y", "submit_cpu_z")
        .replace(
            '{cpus: 8, array: "0-3"}',
            '{cpus: 2, mem: 8G, time: "1-00:00:00", array: "0-9", throttle: 3}',
        )
    )
    f = _campaign(rig, body)
    result = rig("act", "submit", f, "--stage", "cpu2", "--indices=4,7")
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["argv"] == [
        "--partition=ral",
        "--cpus-per-task=2",
        "--mem=8G",
        "--time=1-00:00:00",
        "--array=4,7%3",
        "submit_cpu_z",
    ]
    (line,) = _act_lines(rig, "packet_two")
    assert line["args"] == ["--stage=cpu2", "--indices=4,7"]


def test_act_all_stages_in_file_order(rig):
    body = (
        "campaign: packet_two\nstages:\n"
        + CPU_STAGE
        + CPU_STAGE.replace("  cpu:", "  cpu2:").replace("submit_cpu_y", "submit_cpu_z")
    )
    f = _campaign(rig, body)
    result = rig("act", "submit", f, "--stage=cpu")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c["argv"][-1] for c in rig.sbatch_calls()] == ["submit_cpu_y"]
    result = rig("act", "submit", f)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c["argv"][-1] for c in rig.sbatch_calls()] == [
        "submit_cpu_y",
        "submit_cpu_y",
        "submit_cpu_z",
    ]
    assert len(_act_lines(rig, "packet_two")) == 2  # one line per act, not per stage


def test_act_gpu_stage_with_gres(rig):
    f = _campaign(rig, "campaign: packet_gpu\nstages:\n" + GPU_STAGE)
    result = rig("act", "submit", f)
    if CPU_ONLY:
        assert result.returncode != 0
        assert "CPU jobs" in result.stderr and "hpc_ral.md" in result.stderr
        assert rig.ssh_calls() == [] and rig.sbatch_calls() == []
        return
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["argv"] == [
        "--partition=gpu",
        "--cpus-per-task=4",
        "--mem=16G",
        "--time=06:00:00",
        "--array=0-9%2",
        "--gres=gpu:1",
        "submit_gpu_x",
    ]
    assert Path(call["cwd"]) == rig.remote_root / "hpc" / "batch_gpu"


@pytest.mark.parametrize("partition", ["gpu", "ral,gpu", "gpu,ral"])
def test_act_cpu_stage_on_a_gpu_partition_is_refused_before_any_log_line(rig, partition):
    # The bad stage is not the one selected: the whole file is linted first.
    body = (
        "campaign: packet_bad\nstages:\n"
        + CPU_STAGE
        + CPU_STAGE.replace("  cpu:", "  bad:").replace("partition: ral", f"partition: {partition}")
    )
    f = _campaign(rig, body)
    for extra in ([], ["--dry-run"], ["--stage", "cpu"]):
        result = rig("act", "submit", f, *extra)
        assert result.returncode != 0
        assert "hpc_ral.md" in result.stderr
    assert rig.ssh_calls() == []
    assert rig.sbatch_calls() == []
    assert not (rig.remote_root / "campaign" / "packet_bad").exists()


def test_act_unwritable_log_runs_nothing(rig):
    f = _cpu_campaign(rig)
    log_dir = rig.remote_root / "campaign" / "packet_cpu"
    log_dir.mkdir(parents=True)
    (log_dir / "actions.log").mkdir()  # a directory where the log should be
    for extra in ([], ["--dry-run"]):
        result = rig("act", "submit", f, *extra)
        assert result.returncode != 0
        assert "nothing was done" in result.stderr
        assert "dry run, not submitted" not in result.stdout
    assert rig.sbatch_calls() == []


@pytest.mark.parametrize(
    "args",
    [
        ["--stag", "cpu"],  # abbreviations are refused
        ["--dry"],
        ["--ind=0"],
        ["--stage"],  # missing value
        ["--stage", "--dry-run"],
        ["--stage="],
        ["--stage", "cpu", "--stage", "cpu"],
        ["--partition=gpu"],
        ["--indices", "0;id"],
        ["--indices", "a-b"],
        ["--stage", "nope"],  # no such stage
        ["extra_word"],
    ],
)
def test_act_bad_arguments_are_refused_before_ssh(rig, args):
    f = _cpu_campaign(rig)
    result = rig("act", "submit", f, *args)
    assert result.returncode != 0
    assert "act:" in result.stderr
    assert rig.ssh_calls() == []


@pytest.mark.parametrize(
    "act_args",
    [
        ["submit"],  # no campaign file
        ["submit", "hpc/missing.yaml"],
        ["submit", "hpc/sync"],  # not a .yaml
        ["frobnicate", "x.yaml"],
        ["submit", "hpc/$(id).yaml"],
    ],
)
def test_act_bad_action_or_file_is_refused_before_ssh(rig, act_args):
    result = rig("act", *act_args)
    assert result.returncode != 0
    assert "act:" in result.stderr
    assert rig.ssh_calls() == []


@pytest.mark.parametrize(
    "action", ["resubmit", "hold", "release", "throttle", "update-pending", "cancel"]
)
def test_act_other_euclid_actions_are_not_supported_here(rig, action):
    result = rig("act", action, "x.yaml", "1")
    assert result.returncode != 0
    assert "not supported here" in result.stderr
    assert rig.ssh_calls() == []


@pytest.mark.parametrize(
    "body, message",
    [
        ("campaign: [unclosed\n", "not valid YAML"),
        ("stages: {}\n", "'campaign'"),
        ("campaign: x\nstages: {}\n", "non-empty"),
        (
            "campaign: x\nstages:\n  s: {script: batch_cpu/y, partition: ral, resources: {time: 24:00:00}}\n",
            "quote",
        ),
        ("campaign: x\nstages:\n  s: {script: ../etc/y, partition: ral}\n", "not a file under"),
        ("campaign: x\nstages:\n  s: {script: batch_cpu/y, partition: cpu}\n", "partition must be"),
        (
            "campaign: x\nstages:\n  s: {script: batch_cpu/y, partition: ral, resources: {qos: high}}\n",
            "unknown resource",
        ),
        (
            "campaign: x\nstages:\n  s: {script: batch_cpu/y, partition: ral, resources: {throttle: 2}}\n",
            "throttle without",
        ),
        (
            "campaign: x\nstages:\n  s: {script: batch_cpu/y, partition: ral, resources: {mem: 16G; id}}\n",
            "refusing mem",
        ),
    ],
)
def test_act_malformed_campaign_files_are_refused_before_ssh(rig, body, message):
    f = _campaign(rig, body)
    result = rig("act", "submit", f, "--dry-run")
    assert result.returncode != 0
    assert message in result.stderr, result.stderr
    assert rig.ssh_calls() == []


def test_act_without_pyyaml_says_so(rig, tmp_path):
    shadow = tmp_path / "no_yaml"
    (shadow / "yaml").mkdir(parents=True)
    (shadow / "yaml" / "__init__.py").write_text("raise ImportError('no yaml here')\n")
    f = _cpu_campaign(rig)
    result = rig("act", "submit", f, "--dry-run", extra_env={"PYTHONPATH": str(shadow)})
    assert result.returncode != 0
    assert "PyYAML is not installed" in result.stderr
    assert rig.ssh_calls() == []


def test_act_the_shipped_example_dry_runs(rig):
    shutil.copy(SYNC.parent / "campaign.yaml.example", rig.laptop / "hpc" / "campaign.yaml.example")
    result = rig("act", "submit", "hpc/campaign.yaml.example", "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    (line,) = _act_lines(rig, "example")
    assert line["args"] == ["--dry-run"] and line["exit"] == 0
    assert rig.sbatch_calls() == []


# Review finding 3: a stage is a GPU stage only with gres gpu:N or gpu:<type>:N
# (N >= 1), and a GPU stage, a batch_gpu/ script and a gpu partition go together.


def _stage(script, partition, gres=None):
    resources = '{cpus: 4, array: "0-1"' + (f', gres: "{gres}"' if gres is not None else "") + "}"
    return (
        "campaign: packet_gres\nstages:\n  s:\n"
        f"    script: {script}\n    partition: {partition}\n    resources: {resources}\n"
    )


@pytest.mark.parametrize(
    "script, partition, gres, message",
    [
        ("batch_gpu/submit_gpu_x", "gpu", "none", "refusing gres 'none'"),
        ("batch_gpu/submit_gpu_x", "gpu", "gpu:0", "refusing gres 'gpu:0'"),
        ("batch_gpu/submit_gpu_x", "gpu", "gpu:a100:0", "refusing gres 'gpu:a100:0'"),
        ("batch_gpu/submit_gpu_x", "gpu", "gpu", "refusing gres 'gpu'"),
        ("batch_gpu/submit_gpu_x", "gpu", "gpu:01", "refusing gres 'gpu:01'"),
        ("batch_gpu/submit_gpu_x", "gpu", "mps:1", "refusing gres 'mps:1'"),
        # gres missing on a batch_gpu script: a CPU stage on gpu, or a batch_gpu script on ral.
        ("batch_gpu/submit_gpu_x", "gpu", None, "hpc_ral.md"),
        ("batch_gpu/submit_gpu_x", "ral,gpu", None, "hpc_ral.md"),
        ("batch_gpu/submit_gpu_x", "ral", None, "batch_gpu/ script needs a GPU gres"),
        # a gpu partition with a batch_cpu script, gres or not.
        ("batch_cpu/submit_cpu_y", "gpu", "gpu:1", "hpc_ral.md"),
        ("batch_cpu/submit_cpu_y", "gpu,ral", "gpu:a100:2", "hpc_ral.md"),
        # a GPU gres on a batch_cpu script, or a GPU stage off the gpu partition.
        ("batch_cpu/submit_cpu_y", "ral", "gpu:1", "must be under batch_gpu/"),
        ("batch_gpu/submit_gpu_x", "ral", "gpu:1", "must name the gpu partition"),
    ],
)
def test_act_gres_must_be_a_real_gpu_request_on_a_batch_gpu_script(
    rig, script, partition, gres, message
):
    f = _campaign(rig, _stage(script, partition, gres))
    for extra in ([], ["--dry-run"]):
        result = rig("act", "submit", f, *extra)
        assert result.returncode != 0
        if CPU_ONLY and "gpu" in partition.split(",") and not message.startswith("refusing"):
            assert "CPU jobs" in result.stderr, result.stderr
        else:
            assert message in result.stderr, result.stderr
    assert rig.ssh_calls() == [] and rig.sbatch_calls() == []
    assert not (rig.remote_root / "campaign" / "packet_gres").exists()


@pytest.mark.parametrize("gres", ["gpu:1", "gpu:a100:2"])
def test_act_valid_gpu_gres_is_passed_to_sbatch(rig, gres):
    f = _campaign(rig, _stage("batch_gpu/submit_gpu_x", "gpu", gres))
    result = rig("act", "submit", f)
    if CPU_ONLY:
        assert result.returncode != 0
        assert "CPU jobs" in result.stderr
        assert rig.ssh_calls() == [] and rig.sbatch_calls() == []
        return
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = rig.sbatch_calls()
    assert call["argv"] == [
        "--partition=gpu",
        "--cpus-per-task=4",
        "--array=0-1",
        f"--gres={gres}",
        "submit_gpu_x",
    ]
    assert Path(call["cwd"]) == rig.remote_root / "hpc" / "batch_gpu"


# Review finding 11: the campaign name is a directory under campaign/ on RAL, so never
# "." or ".." (which would put actions.log in the project root or above it).


@pytest.mark.parametrize("name", [".", "..", "...", ".hidden", "-x", ""])
def test_act_dot_and_dash_campaign_names_are_refused(rig, name):
    f = _campaign(rig, f'campaign: "{name}"\nstages:\n' + CPU_STAGE)
    result = rig("act", "submit", f, "--dry-run")
    assert result.returncode != 0
    assert "'campaign' must be a name" in result.stderr, result.stderr
    assert rig.ssh_calls() == []
    assert not (rig.remote_root / "actions.log").exists()
    assert not (rig.remote_root.parent / "actions.log").exists()


@pytest.mark.parametrize("stage", [".", ".."])
def test_act_dot_stage_names_are_refused(rig, stage):
    f = _campaign(
        rig, "campaign: packet_dot\nstages:\n" + CPU_STAGE.replace("  cpu:", f'  "{stage}":')
    )
    result = rig("act", "submit", f, "--dry-run")
    assert result.returncode != 0
    assert "stage names" in result.stderr, result.stderr
    assert rig.ssh_calls() == []


def test_act_campaign_name_with_inner_dots_is_fine(rig):
    f = _campaign(rig, "campaign: run_1.2-b\nstages:\n" + CPU_STAGE)
    result = rig("act", "submit", f, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_act_lines(rig, "run_1.2-b")) == 1
