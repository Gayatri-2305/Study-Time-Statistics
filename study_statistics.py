"""Study-time statistics mini-lab.

Run: python study_statistics.py
Outputs are written to the outputs/ directory beside this file.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

STUDY_HOURS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
QUIZ_MARKS = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


def validate_paired_data(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Inputs must be one-dimensional arrays of equal length.")
    if len(x) < 2:
        raise ValueError("At least two paired observations are required.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Inputs must contain only finite numbers.")
    return x, y


def summarize(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Provide a non-empty one-dimensional array of finite numbers.")
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)) if values.size > 1 else None,
        "population_std_dev": float(np.std(values, ddof=0)),
    }


def correlation(x, y):
    x, y = validate_paired_data(x, y)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def covariance(x, y):
    x, y = validate_paired_data(x, y)
    return float(np.cov(x, y, ddof=1)[0, 1])


def gradient_descent(x, y, learning_rate, iterations=200):
    """Fit standardized y = slope * standardized x + intercept using MSE."""
    x, y = validate_paired_data(x, y)
    if learning_rate <= 0 or iterations < 1:
        raise ValueError("Learning rate and iteration count must be positive.")

    x_std = (x - np.mean(x)) / np.std(x)
    y_std = (y - np.mean(y)) / np.std(y)
    slope = 0.0
    intercept = 0.0
    losses = []

    for _ in range(iterations + 1):
        predictions = slope * x_std + intercept
        errors = predictions - y_std
        losses.append(float(np.mean(errors ** 2)))
        grad_slope = 2 * np.mean(errors * x_std)
        grad_intercept = 2 * np.mean(errors)
        slope -= learning_rate * grad_slope
        intercept -= learning_rate * grad_intercept

    return slope, intercept, losses


def write_report():
    OUTPUT_DIR.mkdir(exist_ok=True)
    x, y = validate_paired_data(STUDY_HOURS, QUIZ_MARKS)
    stats = summarize(x)
    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    dot = float(np.dot(vector_a, vector_b))
    cov = covariance(x, y)
    corr = correlation(x, y)

    outlier_hours = x.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = summarize(outlier_hours)
    constant = np.full(8, 5.0)
    constant_corr = correlation(constant, y)

    rates = [0.01, 0.1, 0.5]
    histories = {}
    final_params = {}
    for rate in rates:
        slope, intercept, losses = gradient_descent(x, y, rate)
        histories[rate] = losses
        final_params[rate] = (slope, intercept)

    lines = [
        "STUDY-TIME STATISTICS — ACTUAL PROGRAM OUTPUT",
        "=" * 54,
        f"Study hours: {x.tolist()}",
        f"Quiz marks:  {y.tolist()}",
        "",
        "Study-hour descriptive statistics:",
        f"  Count: {stats['count']}",
        f"  Mean: {stats['mean']:.6f}",
        f"  Median: {stats['median']:.6f}",
        f"  Population variance (ddof=0): {stats['population_variance']:.6f}",
        f"  Sample variance (ddof=1): {stats['sample_variance']:.6f}",
        f"  Population standard deviation: {stats['population_std_dev']:.6f}",
        "",
        f"Dot product [1, 2, 3] · [4, 5, 6]: {dot:.6f}",
        f"Sample covariance (hours, marks): {cov:.6f}",
        f"Pearson correlation (hours, marks): {corr:.6f}",
        "",
        "Outlier experiment (replace 5.0 hours with 25.0 hours):",
        f"  Original mean: {stats['mean']:.6f}; outlier mean: {outlier_stats['mean']:.6f}",
        f"  Original median: {stats['median']:.6f}; outlier median: {outlier_stats['median']:.6f}",
        f"  Original population variance: {stats['population_variance']:.6f}",
        f"  Outlier population variance: {outlier_stats['population_variance']:.6f}",
        "",
        f"Constant-vector correlation: {constant_corr} (undefined because standard deviation is zero)",
        "",
        "Gradient descent (standardized feature and target; MSE; 200 iterations):",
    ]
    for rate in rates:
        losses = histories[rate]
        slope, intercept = final_params[rate]
        lines.append(
            f"  learning_rate={rate}: initial_loss={losses[0]:.8f}, "
            f"final_loss={losses[-1]:.8f}, decreased={losses[-1] < losses[0]}, "
            f"slope={slope:.6f}, intercept={intercept:.6f}"
        )
    lines += [
        "",
        "Interpretation:",
        "- The paired synthetic data show a positive association, but correlation does not establish causation.",
        "- Replacing 5.0 with 25.0 increases the mean and population variance; the median changes less.",
        "- A constant vector has zero standard deviation, so Pearson correlation is undefined.",
        "- The learning-rate comparison is made from identical zero starting parameters on standardized data.",
    ]
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "results.txt").write_text(report, encoding="utf-8")

    plt.figure(figsize=(9, 5.5))
    for rate in rates:
        plt.plot(range(len(histories[rate])), histories[rate], label=f"Learning rate {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (standardized target)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradient_descent.png", dpi=160)
    plt.close()
    print(report)


if __name__ == "__main__":
    write_report()
