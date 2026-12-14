# Project Plan — Study-time Statistics

## Input
- Eight fictional daily study-hour values: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`.
- Paired fictional quiz marks: `[42, 48, 55, 62, 68, 74, 81, 88]`.
- A small pair of vectors for the dot-product demonstration.
- An outlier scenario created by replacing the final study-hour value (5.0) with 25.0.
- A constant-vector boundary case.

## Expected output
- Mean, median, population variance, sample variance and population standard deviation.
- Dot product, sample covariance and Pearson correlation.
- Before/after outlier summaries.
- Correlation handling for a constant vector (undefined / `None`, without a crash).
- Gradient-descent loss histories for learning rates 0.01 and 0.1, plus a loss-versus-iteration plot.
- A text report and automated test results.

## Order of operations
1. Define and validate the paired input data.
2. Calculate descriptive statistics and vector operations.
3. Calculate covariance and correlation.
4. Repeat the summary after introducing the outlier.
5. Check the constant-vector boundary case.
6. Standardize the study-hour feature and quiz-mark target, then run linear-regression gradient descent from identical zero initial parameters at learning rates 0.01, 0.1 and 0.5.
7. Save the report and plot under `outputs/`.
8. Run automated tests and record their actual results.

## Dependencies
- Python 3.9 or newer
- NumPy
- Matplotlib
- `unittest` (included with Python)

The data are synthetic teaching values; no external dataset or model download is required.
