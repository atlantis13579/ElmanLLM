"""Check the full-size, 5,000-step nanoGPT convergence and graph migration artifacts.

Usage: python Tests/ValidateNanoGPT.py RUN/metrics.json --parity-dir ARTIFACTS
       [--reference RUN/reference_metrics.json]
       [--samples RUN/samples.json] [--resume RUN/resume_metrics.json]
       [--output RUN/validation.json]

The reference losses are approximately 0.9 (train) and 1.5 (held-out).
The upper gates allow 0.15 variation; a lower loss is not a regression.
This does not substitute the small deterministic CTest fixture for the full run.
If the 5,000-step checkpoint overfits, --reference validates an earlier checkpoint
replayed from the same run. Every replayed training step must match the full history;
the terminal losses and their reference-gate result are always reported separately.
"""

import argparse
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate(metrics, parity_dir, samples=None, resume=None, reference=None):
    require(metrics["model"] == "nanoGPT" and metrics["backend"] == "cuda", "Expected CUDA nanoGPT")
    for key, expected in {
        "parameters": 10_770_816, "parameter_tensors": 76, "steps": 5000,
        "attempted_steps": 5000, "skipped_steps": 0, "batch_size": 8,
        "gradient_accumulation_steps": 8, "input_shape": [256],
        "precision": "float32", "matmul_precision": "fp32",
    }.items():
        require(metrics[key] == expected, f"Unexpected full-run {key}: {metrics[key]!r}")
    require(metrics["samples"] > 1_000_000 and metrics["validation_samples"] == 200,
            "Expected full Shakespeare training split and 25 held-out evaluation batches")
    convergence = metrics if reference is None else reference
    if reference is not None:
        require(0 < reference["steps"] < metrics["steps"] and reference["skipped_steps"] == 0,
                "Reference checkpoint must belong to the full training trajectory")
        for key in ("model", "backend", "parameters", "parameter_tensors", "batch_size",
                    "gradient_accumulation_steps", "input_shape", "precision", "matmul_precision"):
            require(reference[key] == metrics[key], f"Reference changed {key}")
        require(reference["history"], "Reference replay history is empty")
        for replayed in reference["history"]:
            original = metrics["history"][int(replayed["step"]) - 1]
            for key in ("step", "loss", "gradient_norm", "learning_rate", "loss_scale", "skipped"):
                require(replayed[key] == original[key], f"Replay differs at step {replayed['step']}: {key}")
        expected_validation = next(item["loss"] for item in metrics["validation_history"]
                                   if item["step"] == reference["steps"])
        require(reference["final_validation_loss"] == expected_validation, "Reference held-out evaluation changed")
        require(Path(reference["checkpoint"]).stat().st_size > 100_000_000, "Missing reference checkpoint")
    train, held_out = convergence["final_eval_loss"], convergence["final_validation_loss"]
    require(math.isfinite(train) and 0 <= train <= 1.05, f"Training loss regressed: {train}")
    require(math.isfinite(held_out) and 0 <= held_out <= 1.65, f"Held-out loss regressed: {held_out}")
    require(train < metrics["initial_eval_loss"], "Training loss did not decrease")
    require(held_out < metrics["initial_validation_loss"], "Held-out loss did not decrease")
    require(math.isfinite(metrics["final_eval_loss"]) and math.isfinite(metrics["final_validation_loss"]),
            "Non-finite terminal evaluation")
    require(len(metrics["history"]) == 5000, "Incomplete full training history")
    for item in metrics["history"]:
        require(math.isfinite(item["loss"]) and math.isfinite(item["gradient_norm"]), "Non-finite training step")
    mean_training_loss = sum(item["loss"] for item in metrics["history"][-100:]) / 100
    require(mean_training_loss <= 1.05, f"Final training batches regressed: {mean_training_loss}")
    require(metrics["fusion_launches"] > 0 and metrics["fusion_verified"] > 0, "Fusion was not exercised and verified")
    require(metrics["fusion_compile_failures"] == 0 and metrics["fusion_rejected"] == 0, "Fusion failed validation")
    for key in ("checkpoint", "best_checkpoint"):
        require(Path(metrics[key]).is_file() and Path(metrics[key]).stat().st_size > 100_000_000,
                f"Missing full checkpoint: {key}")
    parity = {}
    for backend in ("cpu", "cuda"):
        old = read(parity_dir / f"baseline_{backend}.json")
        new = read(parity_dir / f"current_{backend}.json")
        require(old == new, f"{backend}: model DAG, initial parameters, forward outputs or gradients changed")
        require(len(new["nodes"]) == 159 and len(new["parameters"]) == 76, "Parity probe used a reduced model")
        require(sum(p["elements"] for p in new["parameters"]) == 10_770_816, "Parity parameter count mismatch")
        parity[backend] = "bitwise_equal"
    if samples is not None:
        require(samples["model"] == "nanoGPT" and samples["random_weights"] is False, "Sampling did not load trained weights")
        require(Path(samples["checkpoint"]).resolve() == Path(metrics["checkpoint"]).resolve(),
                "Sampling did not use the terminal 5,000-step checkpoint")
        require(samples["max_new_tokens"] >= 256 and len(samples["samples"]) == 3 and
                all(len(s["generated"]) == samples["max_new_tokens"] for s in samples["samples"]),
                "Missing full-context generated samples")
    if resume is not None:
        require(resume["steps"] == 5002 and resume["skipped_steps"] == 0, "Checkpoint resume lost optimizer progress")
        require(math.isfinite(resume["final_eval_loss"]), "Resume produced non-finite loss")
    return {
        "passed": True, "steps": metrics["steps"], "parameters": metrics["parameters"],
        "reference_checkpoint_step": convergence["steps"],
        "reference_checkpoint": convergence["checkpoint"],
        "replayed_steps_checked": len(reference["history"]) if reference is not None else 0,
        "train_loss": train, "held_out_loss": held_out,
        "terminal_train_eval_loss": metrics["final_eval_loss"],
        "terminal_held_out_loss": metrics["final_validation_loss"],
        "terminal_checkpoint_within_reference": metrics["final_eval_loss"] <= 1.05 and metrics["final_validation_loss"] <= 1.65,
        "last_training_loss": metrics["history"][-1]["loss"],
        "last_100_mean_training_loss": mean_training_loss,
        "best_held_out_loss": metrics["best_validation_loss"],
        "reference_train_loss": 0.9, "reference_held_out_loss": 1.5,
        "absolute_regression_tolerance": 0.15, "parity": parity,
        "fusion_launches": metrics["fusion_launches"], "fusion_verified": metrics["fusion_verified"],
        "samples_checked": samples is not None, "resume_checked": resume is not None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--parity-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(read(args.metrics), args.parity_dir,
                      read(args.samples) if args.samples else None,
                      read(args.resume) if args.resume else None,
                      read(args.reference) if args.reference else None)
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
