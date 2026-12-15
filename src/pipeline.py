
import subprocess
import sys
import time

PIPELINE_STEPS = [
    ("Data preparation", "src.prepare_data"),
    ("Data validation", "src.validate_data"),
    ("COMPAS audit", "src.audit_compas"),
    ("Model training", "src.train"),
    ("Baseline evaluation", "src.evaluate"),
    ("Fairness mitigation", "src.mitigate"),
    ("Scientific comparison", "src.compare"),
    ("MLflow tracking", "src.tracking"),
    ("Model registration", "src.register_models"),
]


def run_step(name, module):
    print("\n" + "=" * 70, flush=True)
    print(f"PIPELINE STEP: {name}", flush=True)
    print("=" * 70, flush=True)

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, "-m", module],
        check=True,
    )

    elapsed = time.perf_counter() - start

    print(
        f"{name}: PASSED ({elapsed:.2f}s)",
        flush=True,
    )


def main():
    start = time.perf_counter()

    print("=" * 70, flush=True)
    print("COMPAS FAIRNESS MLOPS PIPELINE", flush=True)
    print("=" * 70, flush=True)

    for index, (name, module) in enumerate(
        PIPELINE_STEPS, start=1
    ):
        print(
            f"\nStep {index}/{len(PIPELINE_STEPS)}",
            flush=True,
        )

        run_step(name, module)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70, flush=True)
    print("PIPELINE COMPLETED SUCCESSFULLY", flush=True)
    print(f"Completed steps: {len(PIPELINE_STEPS)}")
    print(f"Total execution time: {elapsed:.2f}s")
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
