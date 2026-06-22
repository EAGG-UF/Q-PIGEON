from __future__ import annotations

from dataclasses import dataclass


FEATURES = ["boundary", "distance", "ecr"]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEPS = [1, 5, 10, 15, 20]
SEED_LIST = [10, 20, 30, 40, 50]
TOTAL_BUDGET = 1000
H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
SEQ_IDX = -1
N_STEPS_TEST = 100
T_LIMIT = 100


@dataclass(frozen=True)
class JobSpec:
    model: str
    feature: str | None
    n_samples: int
    n_step: int
    seed: int

    @property
    def key(self) -> str:
        feature = self.feature if self.feature is not None else "raw"
        return f"{self.model}_{feature}_ns{self.n_samples}_step{self.n_step}_seed{self.seed}"


MODEL_MEMORY_REQUIREMENTS_MB = {
    "fullyconv": 16000,
    "unet": 18000,
    "convlstm": 24000,
    "primme": 20000,
}


MODEL_ORDER = ["fullyconv", "unet", "convlstm", "primme"]


def iter_jobs(
    *,
    models: list[str] | None = None,
    features: list[str] | None = None,
    n_samples_list: list[int] | None = None,
    n_steps_list: list[int] | None = None,
    seeds: list[int] | None = None,
) -> list[JobSpec]:
    models = models or MODEL_ORDER
    features = features or FEATURES
    n_samples_list = n_samples_list or SWEEP_N_SAMPLES
    n_steps_list = n_steps_list or SWEEP_N_STEPS
    seeds = seeds or SEED_LIST

    jobs: list[JobSpec] = []
    for model in models:
        if model == "primme":
            for n_samples in n_samples_list:
                for n_step in n_steps_list:
                    for seed in seeds:
                        jobs.append(JobSpec(model=model, feature=None, n_samples=n_samples, n_step=n_step, seed=seed))
            continue

        for feature in features:
            for n_samples in n_samples_list:
                for n_step in n_steps_list:
                    for seed in seeds:
                        jobs.append(JobSpec(model=model, feature=feature, n_samples=n_samples, n_step=n_step, seed=seed))
    return jobs
