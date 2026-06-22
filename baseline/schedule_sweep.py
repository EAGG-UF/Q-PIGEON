from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.job_specs import (
    H5_PATHS,
    MODEL_MEMORY_REQUIREMENTS_MB,
    T_LIMIT,
    TOTAL_BUDGET,
    JobSpec,
    iter_jobs,
)


# One-click defaults. Running this file directly uses exactly this sweep.
# Physical GPU ids from nvidia-smi. On this node, 0/1/3/4 are 11GB RTX 2080 Ti cards,
# and 2/5 are the 49GB Quadro RTX 8000 cards.
ONE_CLICK_SMALL_GPUS = [0, 1, 3, 4]
ONE_CLICK_BIG_GPUS = [2, 5]
ONE_CLICK_MODELS = ["fullyconv", "unet", "convlstm", "primme"]
ONE_CLICK_FEATURES = ["boundary"]
ONE_CLICK_N_SAMPLES = [1, 5, 10, 20]
ONE_CLICK_N_STEPS = [1, 5, 10, 15, 20]
ONE_CLICK_SEEDS = [10, 20, 30, 40, 50]
ONE_CLICK_POLL_SECONDS = 15
ONE_CLICK_MAX_UTIL = 20
ONE_CLICK_LOG_DIR = Path("./data/result/baseline_scheduler_logs")
ONE_CLICK_STATE_PATH = Path("./data/result/baseline_scheduler_state.json")
ONE_CLICK_RESULT_ROOT = Path("./data/result/baseline_single_feature")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule baseline sweep jobs onto idle GPUs.")
    parser.add_argument(
        "--small-gpus",
        type=int,
        nargs="+",
        default=ONE_CLICK_SMALL_GPUS,
        help="Physical CUDA device ids to try first. OOM disables this pool only for that parameter point.",
    )
    parser.add_argument(
        "--big-gpus",
        type=int,
        nargs="+",
        default=ONE_CLICK_BIG_GPUS,
        help="Physical CUDA device ids used after small GPUs or when a model is too large.",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        default=None,
        help="Legacy override: use these physical CUDA device ids as big-only GPUs.",
    )
    parser.add_argument("--models", nargs="+", default=ONE_CLICK_MODELS, choices=["fullyconv", "unet", "convlstm", "primme"])
    parser.add_argument("--features", nargs="+", default=ONE_CLICK_FEATURES, choices=["boundary", "distance", "ecr"])
    parser.add_argument("--n-samples", type=int, nargs="+", default=ONE_CLICK_N_SAMPLES)
    parser.add_argument("--n-steps", type=int, nargs="+", default=ONE_CLICK_N_STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=ONE_CLICK_SEEDS)
    parser.add_argument("--poll-seconds", type=int, default=ONE_CLICK_POLL_SECONDS)
    parser.add_argument("--max-util", type=int, default=ONE_CLICK_MAX_UTIL, help="GPU utilization must be at or below this percent.")
    parser.add_argument("--min-free-mb", type=int, default=None, help="Override per-model memory requirement.")
    parser.add_argument(
        "--small-min-free-mb",
        type=int,
        default=9000,
        help="Minimum free memory for small-GPU trial launches.",
    )
    parser.add_argument("--log-dir", type=Path, default=ONE_CLICK_LOG_DIR)
    parser.add_argument("--state-path", type=Path, default=ONE_CLICK_STATE_PATH)
    parser.add_argument("--result-root", type=Path, default=ONE_CLICK_RESULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def job_command(job: JobSpec, cuda_device: int = 0) -> list[str]:
    cmd = [
        sys.executable,
        "baseline/run_single_job.py",
        "--model",
        job.model,
        "--n-samples",
        str(job.n_samples),
        "--n-step",
        str(job.n_step),
        "--seed",
        str(job.seed),
        "--cuda-device",
        str(cuda_device),
    ]
    if job.feature is not None:
        cmd.extend(["--feature", job.feature])
    return cmd


def query_gpus() -> dict[int, dict[str, int | str]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15)
    out: dict[int, dict[str, int | str]] = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7:
            continue
        idx = int(parts[0])
        out[idx] = {
            "uuid": parts[1],
            "name": parts[2],
            "total_mb": int(parts[3]),
            "used_mb": int(parts[4]),
            "free_mb": int(parts[5]),
            "util_pct": int(parts[6]),
        }
    return out


def load_state(path: Path) -> dict:
    if not path.exists():
        return {"done": {}, "failed": {}, "small_gpu_oom_jobs": {}, "small_gpu_oom_models": {}, "small_gpu_ok_models": {}}
    with open(path) as f:
        state = json.load(f)
    state.setdefault("done", {})
    state.setdefault("failed", {})
    state.setdefault("small_gpu_oom_jobs", {})
    state.setdefault("small_gpu_oom_models", {})
    state.setdefault("small_gpu_ok_models", {})
    return state


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    tmp.replace(path)


def required_memory_mb(job: JobSpec, override: int | None) -> int:
    if override is not None:
        return override
    return MODEL_MEMORY_REQUIREMENTS_MB[job.model]


def required_memory_for_pool(job: JobSpec, pool: str, args: argparse.Namespace) -> int:
    if pool == "small":
        return args.small_min_free_mb
    return required_memory_mb(job, args.min_free_mb)


def gpu_groups(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    if args.gpus is not None:
        return [], args.gpus
    small = list(dict.fromkeys(args.small_gpus))
    big = [gpu for gpu in dict.fromkeys(args.big_gpus) if gpu not in set(small)]
    return small, big


def is_oom_log(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    needles = (
        "OutOfMemoryError",
        "CUDA out of memory",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "CUDA error: out of memory",
    )
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 262_144))
            text = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return False
    return any(needle in text for needle in needles)


def select_job_for_gpu(
    pending: list[JobSpec],
    *,
    pool: str,
    small_gpu_oom_jobs: set[str],
    small_gpu_ok_models: set[str],
    small_trial_models: set[str],
) -> tuple[int, JobSpec] | None:
    for idx, job in enumerate(pending):
        if pool == "small":
            if job.key in small_gpu_oom_jobs:
                continue
            if job.model not in small_gpu_ok_models and job.model in small_trial_models:
                continue
        return idx, job
    return None


def migrate_model_oom_state_to_jobs(state: dict) -> int:
    old = state.get("small_gpu_oom_models", {})
    if not old:
        return 0
    jobs = state.setdefault("small_gpu_oom_jobs", {})
    migrated = 0
    for record in old.values():
        job_dict = record.get("job") if isinstance(record, dict) else None
        if not isinstance(job_dict, dict):
            continue
        try:
            job = JobSpec(
                model=job_dict["model"],
                feature=job_dict.get("feature"),
                n_samples=int(job_dict["n_samples"]),
                n_step=int(job_dict["n_step"]),
                seed=int(job_dict["seed"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        jobs.setdefault(job.key, record)
        migrated += 1
    state["small_gpu_oom_models"] = {}
    return migrated


def read_json(path: Path) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def nested_subset_match(cfg: dict, expected: dict) -> bool:
    for key, val in expected.items():
        if key not in cfg:
            return False
        cur = cfg[key]
        if isinstance(val, dict):
            if not isinstance(cur, dict):
                return False
            if not nested_subset_match(cur, val):
                return False
        elif cur != val:
            return False
    return True


def find_matching_train_run(result_root: Path, expected_cfg: dict) -> Path | None:
    train_root = result_root / "train"
    if not train_root.exists():
        return None
    for cfg_path in sorted(train_root.glob("*/config.json"), reverse=True):
        cfg = read_json(cfg_path)
        if cfg is None:
            continue
        if not nested_subset_match(cfg, expected_cfg):
            continue
        ckpt = cfg_path.parent / "checkpoints" / "final.pt"
        if ckpt.exists():
            return cfg_path.parent
    return None


def find_existing_test_run(result_root: Path, run_name: str) -> Path | None:
    test_dir = result_root / "test" / run_name
    metrics = test_dir / "metrics.json"
    return test_dir if metrics.exists() else None


def job_result_root(job: JobSpec, result_root: Path) -> Path:
    if job.model == "primme":
        return result_root / "primme"
    if job.feature is None:
        raise ValueError(f"feature is required for {job.model}")
    return result_root / job.model / job.feature


def expected_train_config(job: JobSpec) -> dict:
    padding_mode = "circular"
    common_training = {
        "n_step": job.n_step,
        "total_budget": TOTAL_BUDGET,
        "t_limit": T_LIMIT,
        "grad_clip": 1.0,
    }
    common_data = {
        "h5_paths": H5_PATHS,
        "n_samples": [job.n_samples],
        "total_sequences": job.n_samples,
    }
    if job.model == "fullyconv":
        return {
            "feature_name": job.feature,
            "model": {
                "in_ch": 1,
                "hidden_ch": 48,
                "depth": 6,
                "out_ch": 1,
                "padding_mode": padding_mode,
            },
            "training": {
                **common_training,
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "lr": 3e-4,
                "save_every": 10,
            },
            "data": common_data,
            "compute": {"seed": job.seed},
        }
    if job.model == "unet":
        return {
            "feature_name": job.feature,
            "model": {"in_ch": 1, "base_ch": 32, "out_ch": 1, "padding_mode": padding_mode},
            "training": {
                **common_training,
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "lr": 3e-4,
                "save_every": 10,
            },
            "data": common_data,
            "compute": {"seed": job.seed},
        }
    if job.model == "convlstm":
        return {
            "feature_name": job.feature,
            "model": {
                "in_ch": 1,
                "base_ch": 32,
                "lstm_hid": None,
                "lstm_layers": 2,
                "padding_mode": padding_mode,
            },
            "training": {
                **common_training,
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "lr": 1e-4,
                "save_every": 10,
                "loss_t": 20,
                "loss_e": 60,
            },
            "data": common_data,
            "compute": {"seed": job.seed},
        }
    if job.model == "primme":
        return {
            "model": {
                "family": "primme_raw",
                "obs_dim": 17,
                "act_dim": 17,
                "pad_mode": "circular",
                "learning_rate": 5e-5,
                "reg": 1.0,
                "num_dims": 2,
            },
            "training": {
                **common_training,
                "protocol": "primme_multistep_rollout_final_supervision_detached",
                "lr": 5e-5,
                "save_every": 20,
            },
            "data": {
                **common_data,
                "feature_set": "raw_primme_features",
            },
            "compute": {"seed": job.seed},
        }
    raise ValueError(f"Unsupported model={job.model!r}")


def find_completed_job(job: JobSpec, result_root: Path) -> tuple[Path, Path] | None:
    root = job_result_root(job, result_root)
    run_dir = find_matching_train_run(root, expected_train_config(job))
    if run_dir is None:
        return None
    test_dir = find_existing_test_run(root, run_dir.name)
    if test_dir is None:
        return None
    return run_dir, test_dir


def mark_disk_completed_jobs(jobs: list[JobSpec], state: dict, result_root: Path) -> int:
    marked = 0
    done = state.setdefault("done", {})
    for job in jobs:
        if job.key in done:
            continue
        completed = find_completed_job(job, result_root)
        if completed is None:
            continue
        run_dir, test_dir = completed
        done[job.key] = {
            "gpu": None,
            "ended": time.strftime("%Y-%m-%d %H:%M:%S"),
            "job": asdict(job),
            "source": "disk-cache",
            "run_dir": str(run_dir),
            "test_dir": str(test_dir),
        }
        marked += 1
    return marked


def prune_stale_done_jobs(jobs: list[JobSpec], state: dict, result_root: Path) -> int:
    removed = 0
    done = state.setdefault("done", {})
    for job in jobs:
        if job.key not in done:
            continue
        if find_completed_job(job, result_root) is not None:
            continue
        done.pop(job.key, None)
        removed += 1
    return removed


def main() -> None:
    args = parse_args()
    small_gpus, big_gpus = gpu_groups(args)
    all_gpus = small_gpus + big_gpus
    jobs = iter_jobs(
        models=args.models,
        features=args.features,
        n_samples_list=args.n_samples,
        n_steps_list=args.n_steps,
        seeds=args.seeds,
    )
    state = load_state(args.state_path)
    migrated_oom = migrate_model_oom_state_to_jobs(state)
    small_gpu_oom_jobs = set(state.get("small_gpu_oom_jobs", {}))
    small_gpu_ok_models = set(state.get("small_gpu_ok_models", {}))
    stale_done = prune_stale_done_jobs(jobs, state, args.result_root)
    disk_done = mark_disk_completed_jobs(jobs, state, args.result_root)
    if migrated_oom or stale_done or disk_done:
        save_state(args.state_path, state)
    pending = [job for job in jobs if job.key not in state.get("done", {})]

    print("[scheduler] one-click baseline sweep", flush=True)
    print(f"[scheduler] models={args.models}  rnn=disabled", flush=True)
    print(f"[scheduler] features={args.features}", flush=True)
    print(f"[scheduler] n_samples={args.n_samples} n_steps={args.n_steps} seeds={args.seeds}", flush=True)
    print(
        f"[scheduler] total jobs={len(jobs)} pending={len(pending)} "
        f"small_gpus={small_gpus} big_gpus={big_gpus}",
        flush=True,
    )
    if disk_done:
        print(f"[scheduler] disk-cache completed jobs marked done={disk_done}", flush=True)
    if stale_done:
        print(f"[scheduler] stale done jobs removed={stale_done}", flush=True)
    if migrated_oom:
        print(f"[scheduler] migrated model-level small-gpu OOM records to jobs={migrated_oom}", flush=True)
    if small_gpu_oom_jobs:
        print(f"[scheduler] small-gpu disabled jobs={len(small_gpu_oom_jobs)}", flush=True)
    if small_gpu_ok_models:
        print(f"[scheduler] small-gpu confirmed models={sorted(small_gpu_ok_models)}", flush=True)
    if args.dry_run:
        for job in pending[:20]:
            small_req = required_memory_for_pool(job, "small", args)
            big_req = required_memory_for_pool(job, "big", args)
            print(f"[dry-run] {job.key} small_req={small_req}MB big_req={big_req}MB", flush=True)
        if len(pending) > 20:
            print(f"[dry-run] ... {len(pending) - 20} more jobs", flush=True)
        return

    args.log_dir.mkdir(parents=True, exist_ok=True)
    running: dict[int, tuple[subprocess.Popen, JobSpec, object, Path, str]] = {}

    while pending or running:
        finished_gpus = []
        for gpu, (proc, job, log_f, log_path, pool) in list(running.items()):
            ret = proc.poll()
            if ret is None:
                continue
            log_f.close()
            finished_gpus.append(gpu)
            ended = time.strftime("%Y-%m-%d %H:%M:%S")
            if ret == 0:
                print(f"[scheduler] done gpu={gpu} job={job.key}", flush=True)
                state.setdefault("done", {})[job.key] = {"gpu": gpu, "ended": ended, "job": asdict(job)}
                if pool == "small":
                    small_gpu_ok_models.add(job.model)
                    state.setdefault("small_gpu_ok_models", {})[job.model] = {"gpu": gpu, "ended": ended}
            else:
                oom = is_oom_log(log_path)
                if pool == "small" and oom:
                    small_gpu_oom_jobs.add(job.key)
                    state.setdefault("small_gpu_oom_jobs", {})[job.key] = {
                        "gpu": gpu,
                        "ended": ended,
                        "job": asdict(job),
                        "log": str(log_path),
                    }
                    pending.insert(0, job)
                    print(
                        f"[scheduler] oom on small gpu={gpu} job={job.key}; "
                        "this parameter point will use big GPUs only; requeued",
                        flush=True,
                    )
                else:
                    reason = " oom" if oom else ""
                    print(f"[scheduler] failed{reason} gpu={gpu} job={job.key} ret={ret}", flush=True)
                    state.setdefault("failed", {})[job.key] = {
                        "gpu": gpu,
                        "ended": ended,
                        "returncode": ret,
                        "oom": oom,
                        "job": asdict(job),
                        "log": str(log_path),
                    }
            save_state(args.state_path, state)

        for gpu in finished_gpus:
            running.pop(gpu, None)

        if pending:
            try:
                gpu_info = query_gpus()
            except Exception as exc:
                raise RuntimeError("Unable to query GPUs with nvidia-smi; run on a GPU node or fix the driver environment.") from exc

            launched = False
            wait_reasons = []
            small_trial_models = {
                job.model
                for _, job, _, _, pool in running.values()
                if pool == "small" and job.model not in small_gpu_ok_models
            }
            for gpu in all_gpus:
                if gpu in running or not pending:
                    continue
                info = gpu_info.get(gpu)
                if info is None:
                    wait_reasons.append(f"gpu={gpu}: not found by nvidia-smi")
                    continue
                pool = "small" if gpu in small_gpus else "big"
                selected = select_job_for_gpu(
                    pending,
                    pool=pool,
                    small_gpu_oom_jobs=small_gpu_oom_jobs,
                    small_gpu_ok_models=small_gpu_ok_models,
                    small_trial_models=small_trial_models,
                )
                if selected is None:
                    wait_reasons.append(f"gpu={gpu}: no pending job eligible for {pool} pool")
                    continue
                job_idx, job = selected
                req_mb = required_memory_for_pool(job, pool, args)
                free_mb = int(info["free_mb"])
                util_pct = int(info["util_pct"])
                if free_mb < req_mb:
                    wait_reasons.append(
                        f"gpu={gpu}: free={free_mb}MB < req={req_mb}MB for {job.model}"
                    )
                    continue
                if util_pct > args.max_util:
                    wait_reasons.append(
                        f"gpu={gpu}: util={util_pct}% > max={args.max_util}% for {job.model}"
                    )
                    continue

                pending.pop(job_idx)
                log_path = args.log_dir / f"{job.key}_gpu{gpu}.log"
                log_f = open(log_path, "a")
                env = os.environ.copy()
                env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
                visible_device = str(info["uuid"])
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = visible_device
                cmd = job_command(job, cuda_device=0)
                print(
                    f"[scheduler] launch {pool} gpu={gpu} free={info['free_mb']}MB job={job.key}",
                    flush=True,
                )
                log_f.write(f"CUDA_DEVICE_ORDER=PCI_BUS_ID\n")
                log_f.write(f"CUDA_VISIBLE_DEVICES={visible_device}  # nvidia-smi index {gpu}\n")
                log_f.write(f"COMMAND: {' '.join(cmd)}\n")
                log_f.flush()
                proc = subprocess.Popen(cmd, cwd=str(_ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
                running[gpu] = (proc, job, log_f, log_path, pool)
                if pool == "small" and job.model not in small_gpu_ok_models:
                    small_trial_models.add(job.model)
                launched = True

            if not launched and wait_reasons:
                running_jobs = ", ".join(f"gpu={gpu}:{job.key}" for gpu, (_, job, _, _, _) in running.items())
                running_msg = f" running=[{running_jobs}]" if running_jobs else ""
                print(
                    f"[scheduler] waiting pending={len(pending)}{running_msg}; "
                    + "; ".join(wait_reasons),
                    flush=True,
                )

        time.sleep(args.poll_seconds)

    print("[scheduler] all jobs completed", flush=True)


if __name__ == "__main__":
    main()
