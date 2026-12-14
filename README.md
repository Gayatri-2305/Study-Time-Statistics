# Week 2 — Study-time Statistics

## Purpose
This mini-project applies descriptive statistics and basic numerical optimization to eight fictional daily study-hour values paired with fictional quiz marks. It demonstrates mean, median, population and sample variance, standard deviation, dot product, covariance, Pearson correlation, an outlier comparison, a constant-vector boundary case, and gradient descent at three learning rates.

This is a small teaching experiment, not a study of real learners. The synthetic data are too small to support broad conclusions. Correlation describes association and does **not** show that additional study hours cause higher quiz marks.

## Data provenance
Both lists are self-created fictional teaching data; no external dataset or download is used. The outlier and constant-vector inputs are generated within the Python script.

## Requirements
- Python 3.9+
- NumPy
- Matplotlib
- `unittest` (part of Python's standard library)

## Setup
Open a terminal in this project folder and run:

```bash
python -m pip install -r requirements.txt
```

## Execution order
1. Generate the numerical report and loss plot:

```bash
python study_statistics.py
```

2. Run the automated tests:

```bash
python -m unittest -v test_study_statistics.py
```

## Output files
The script creates these files inside `outputs/`:
- `results.txt` — actual numerical output and brief interpretation.
- `gradient_descent.png` — loss against iteration for learning rates 0.01, 0.1 and 0.5.

Run the script before opening the output folder. The plot and report are regenerated each time.

## Method and variance convention
Population variance uses `ddof=0` (divide by the number of observations, N). Sample variance uses `ddof=1` (divide by N−1). The reported standard deviation is the population standard deviation. Covariance is the sample covariance. Pearson correlation is returned as undefined (`None`) if either input has zero standard deviation.

For gradient descent, both the input feature and target are standardized. A straight-line model with slope and intercept is optimized using mean squared error. Each learning rate starts with slope = 0 and intercept = 0, and the loss is recorded at every iteration. Standardization keeps the rate comparison numerically stable and makes the runs comparable.

## Calculation checks
For the hand-check test `[1, 2, 3, 4]`, the mean is 2.5 and population variance is 1.25. Its sample variance is 5/3. The dot product `[1, 2, 3] · [4, 5, 6]` is 32.

## Observations
Use the values printed in `outputs/results.txt` as the actual run results. In general, a large high-end outlier pulls the mean and variance upward more strongly than the median. A constant vector has zero standard deviation, making Pearson correlation undefined. Compare the final loss values to see how the learning rates affect convergence on this particular synthetic sample.

## Limitations and boundary behavior
There are only eight synthetic paired observations, so results are illustrative and may not generalize. The constant-vector test deliberately checks a mathematical boundary case: correlation is undefined when either variable has no variation. The outlier is artificial and is used only to demonstrate sensitivity of summary statistics.
