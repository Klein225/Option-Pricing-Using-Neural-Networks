# CLAUDE.md

Guidance for AI assistants working in this repository.

## What this repository is

A master's thesis research project: pricing options (and, more precisely, learning
implied-volatility surfaces) with artificial neural networks, following
McGhee (2018), *"An Artificial Neural Network Representation of the SABR Stochastic
Volatility Model"*, and Antoine Savine's machine-learning-in-finance material.

It is **a collection of Jupyter notebooks and nothing else** — there is no package,
no module, no test suite, no build, no CI, no dependency manifest, and no
`.gitignore`. Every artifact is a `.ipynb` file with its outputs committed, because
the committed outputs (plots, tables, timings, `model.summary()`) *are* the thesis
results. The thesis PDF and the presentation are not in the repo (they were
deleted in recent commits); `README.md` is the only prose.

Because outputs are the deliverable, treat notebooks as *documents*, not as code
that will be re-run in CI.

## Layout

```
Black Scholes Merton/   BSM analytics, Monte Carlo, and first ANN/regression experiments
Heston/                 Heston model: data generation, ANN, DNN, hyper-parameter tuning
SABR/                   SABR model: Hagan approximation, ANN/DNN variants, tuning
Other/                  Stand-alone experiments on NN building blocks
README.md
```

Folder and file names contain spaces, `&`, and parentheses. Always quote paths in
shell commands (`'SABR/SABR Final Version 1.ipynb'`).

### Black Scholes Merton/

| Notebook | Purpose |
| --- | --- |
| `The Black-Scholes-Merton Model (simpel).ipynb` | `euro_vanilla()` closed-form call/put. Pure NumPy/SciPy, tiny. |
| `Black-Scholes-Merton Model with a stock.ipynb` | Same formula fed with IBM data via `pandas_datareader` (Yahoo). |
| `Monte Carlo Simulation.ipynb` | Euler-discretized GBM paths → MC call price on IBM. |
| `Regression_European_Call_in_Black_&_Scholes.ipynb` | Savine's example: linear vs polynomial regression on a simulated payoff, compared with the BS formula. |
| `European_Call_in_Black_&_Scholes_(Antione_Final)_ipnb.ipynb` | The same example with a small "diamond" feed-forward net written in **TensorFlow 1.x** (`%tensorflow_version 1.x`, `tf.placeholder`, `tf.Session`). Colab-only; will not run on TF2. |
| `European_Call_in_Black_&_Scholes_(McGhee_Final).ipynb` | McGhee-style net (1 hidden layer, 1000 softplus units) learning BSM call prices from 100 000 random `(S, K, T, r, sigma)` draws. |
| `European_Call_in_Black_&_Scholes_(McGhee_Final)_V2.ipynb` | Same, wrapped in `number_of_layers_neurons(Layers, Neurons)` to sweep 1–3 hidden layers. |

### Heston/

| Notebook | Purpose |
| --- | --- |
| `Heston Version 3.ipynb` | **Data-generation / setup notebook.** `heston_call()` via the Lewis/Lipton Fourier integral, `bsm_call_option` class plus Newton-Raphson / Brent / bisection root finders for implied vol, the random parameter sampler, and the `to_csv` calls that produce the Heston datasets. Start here to understand where the data comes from. |
| `Heston Final Version 1.ipynb` | The production **ANN** (1×1000 ReLU) — final numbers, error distributions, smiles, timing comparison vs. the analytic model. |
| `Deep Heston Final Version 1.ipynb` | The production **DNN** (4×400 ReLU) on the doubled dataset, plus Breeden–Litzenberger PDF/CDF, volatility surface, contour/heatmap error plots, layer-count comparison and speed benchmark. Largest notebook (135 cells). |
| `Heston Hyperparameter Version 3.ipynb` | TensorBoard HParams grid over units / optimizer / learning rate / activation / batch size (ANN). |
| `Heston Hyperparameter tuning (DNN).ipynb` | Same for the DNN, adding dropout. |
| `Heston Hyperparameter Depth tuning.ipynb` | Depth sweep at (roughly) constant parameter count: 2×689, 3×489, 4×400 … |

### SABR/

| Notebook | Purpose |
| --- | --- |
| `The SABR Implied Volatilities.ipynb` | `haganLogNormalApprox()` — the Hagan et al. lognormal approximation — and the parameter-sensitivity plots (effect of `F`, `xi`, `sigma_0`, `rho`, `T`). |
| `SABR Final Version 1.ipynb` | Production **ANN** on Hagan-approximation data (1×1000 ReLU). Reference implementation for the whole SABR family. |
| `SABR Final ELU.ipynb` / `SABR Final Softplus.ipynb` | Identical pipeline, hidden activation swapped to `elu` / `softplus` (softplus also uses `lr=0.001`). |
| `SABR Final (As light as possible).ipynb` | Smallest usable net: 250 units, and note the **output layer uses `relu`**, not `linear`. |
| `SABR Final Version 1 - Integration.ipynb` | ANN trained on the *integration*-based SABR dataset (`SABR_data_input_int.csv`). |
| `SABR Final Integration (DNN).ipynb` | 4×400 DNN on the integration dataset. |
| `SABR Hyperparameter Version 1.ipynb` | TensorBoard HParams grid for the SABR ANN. |

Note: the notebook that *generates* the SABR CSVs is not in the repo — only the
Hagan approximation notebook and the consumers of the CSVs are. Do not assume a
generator exists; say so rather than inventing one.

### Other/

Small didactic experiments, most of them reusing the Heston CSVs (often only the
first 5 000 rows) as a convenient regression benchmark:

- `Activation Functions.ipynb` — plots of sigmoid/tanh/ReLU/… and their derivatives.
- `Activation Functions comparisons.ipynb` — `build_model_relu/tanh/…` trained side by side.
- `Initializers.ipynb` — Glorot uniform vs. random normal.
- `Optimizing Gradient Descent.ipynb` — batch vs. mini-batch vs. stochastic GD, batch-norm toggles.
- `Gradient Descent Optimization Algorithms.ipynb` — Adam/RMSProp/SGD/momentum comparison.
- `Early_stopping.ipynb` — early stopping on a polynomial `SGDRegressor` (sklearn only).
- `Sobol.ipynb` — quasi-random (Sobol, via `chaospy`) vs. pseudo-random sampling of the Heston parameters.

## The standard notebook pipeline

Every "Final"/production notebook (Heston and SABR) follows the same cell order.
Match it when adding or editing cells:

1. `display(HTML("<style>.container { width:90% !important; }</style>"))` — widen Jupyter.
2. Imports (one big block, see below) + `%load_ext tensorboard`.
3. `pd.read_csv(...)` of the input/output CSVs, then `del raw_...['Unnamed: 0']`
   (the `to_csv` writes an index column).
4. `Options_input = raw_Options_input.copy()`.
5. Split with `DataFrame.sample(frac=..., random_state=42)` + `.drop(index)` —
   **not** `train_test_split`. `frac=0.9` in the older Heston notebooks,
   `frac=0.96666666666667` (290 000 train / 10 000 test) in the final ones.
6. `train_stats = train_dataset.describe().T`.
7. Normalize with a hand-written `norm(x)`:
   - Heston (and the tuning notebooks): standardization `(x - mean) / std`.
   - SABR final notebooks: min–max `(x - min) / (max - min)`.
   Test data is normalized with **training** statistics. Labels are left raw and
   converted with `np.asarray`.
8. `build_model()` → `model.summary()` → sanity `model.predict` on 10 rows
   (comment says: no NaNs, or something is wrong).
9. Training cell, prefixed `%%time`, with the callback set described below.
10. `%tensorboard --logdir logs/fit`.
11. `plot_history(history)`, `model.evaluate`, prediction-vs-truth scatter,
    error histogram, hand-rolled `r_squared(y, y_hat)`.
12. Smile plots (`seaborn.lineplot` over the ten strikes), `CubicSpline`
    interpolation, percent-error box/scatter plots, and finally the
    `timeit`/`threading`-based speed comparison against the analytic pricer.

### Model conventions

```python
weights_initializer = keras.initializers.GlorotUniform(seed=42)
bias_initializer    = keras.initializers.Zeros()

keras.models.Sequential([
    keras.layers.InputLayer(input_shape=[len(train_dataset.keys())]),
    keras.layers.Dense(hidden_layer_size, activation='relu',
                       kernel_initializer=weights_initializer,
                       bias_initializer=bias_initializer, name='Layer_1'),
    keras.layers.Dense(output_size, activation='linear', name='Output_layer'),
])
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001, beta_1=0.9, beta_2=0.999,
                                     epsilon=1e-07, amsgrad=False, name='Adam')
model.compile(optimizer=optimizer, loss='mean_squared_error',
              metrics=['mean_squared_error'])
```

- `output_size = 10` everywhere: the net maps model parameters → a whole
  ten-strike smile in one forward pass. That is the point of the McGhee design.
- Layers are explicitly named `Layer_1 … Layer_n`, `Output_layer`.
- Output activation is `linear` (regression) — the one exception is the "light"
  SABR notebook.
- Widths in use: 1000 (ANN), 400 (DNN, ×4 layers), 250 (light), 689/489 (depth sweep).

### Training callbacks

```python
batch_size  = 32          # 1000 in the older Heston notebooks
max_epochs  = 1000000     # effectively unbounded; stopping is by callback
early_stopping         = EarlyStopping(monitor='val_loss', patience=200)
tensorboard_callback   = TensorBoard(log_dir="logs/fit/{NAME}", histogram_freq=1)
time_stopping_callback = tfa.callbacks.TimeStopping(seconds=10*60*60, verbose=1)
model_checkpoint       = tf.keras.callbacks.ModelCheckpoint(
    filepath="logs/fit/weights.{epoch:02d}-{val_loss:.2f}.hdf5", ...)
history = model.fit(..., validation_split=0.08, verbose=0,
                    callbacks=[early_stopping, PrintDot(), time_stopping_callback,
                               tensorboard_callback])
```

`PrintDot` (a `keras.callbacks.Callback` printing one dot per epoch) is redefined
inline in each notebook — there is no shared module, and duplication across
notebooks is the established style. Do not try to factor it out.

### Hyper-parameter tuning convention

Tuning notebooks use `tensorboard.plugins.hparams.api as hp` (never Keras Tuner
or sklearn search):

```python
HP_NUM_UNITS = hp.HParam('num_units', hp.Discrete([500, 750, 1000]))
HP_OPTIMIZER = hp.HParam('optimizer', hp.Discrete(['Adam', 'SGD', 'RMSProp']))
...
def train_val_model(hparams): ...     # builds, fits, returns MSE
def run(run_dir, hparams):            # writes tf.summary.scalar(METRIC_MSE, ...)
# nested for-loops over every combination, logging to logs/hparam_tuning/run-N
```

## Data

**No CSV or model file is committed.** Every notebook loads data through absolute
paths from the author's laptop:

```
/Users/Marcklein/Desktop/Master Thesis/Option pricing using Neural Networks/Python/<Model>/<file>.csv
```

Files referenced: `Heston_data_{input,output}.csv`, `..._input1/output1.csv`,
`Heston_data_{input,output}_deep_{train,test,test_wide}.csv`,
`Heston_data_{input,output}_heatmap.csv`, `SABR_data_{input,output}.csv`,
`SABR_data_{input,output}_int.csv`, and the legacy `Options_{input,output}.csv`.
These are unreachable from any other machine, so **the notebooks cannot be
re-executed as-is** — only the Heston setup notebook and the pure-formula
notebooks are self-contained. If a task requires running one, either regenerate
the data with `Heston Version 3.ipynb` or repoint the paths, and say clearly which
you did. Do not silently "fix" the paths in unrelated edits.

Dataset schemas:

| Dataset | Inputs | Outputs |
| --- | --- | --- |
| Heston | `tau, r, sigma, rho, nu, theta, kappa` (7) — `S = 1`, strikes fixed at `np.arange(0.8, 1.3, 0.05)` | `imp vol K1 … imp vol K10` |
| SABR | `T, sig_0, xi, rho, K_0 … K_9` (14) — strikes are inputs here | 10 implied vols |

Sizes actually used in the final runs: Heston ANN 290 000 / 10 000 train/test;
Heston DNN 598 954 / 9 998 (+ a 9 976-row "wide" test set); SABR 290 000 / 10 000.
Sampling is seeded (`npr.seed(42)`, `random_state=42`) and uses
`npr.randint(...)/scale` for the parameter draws.

## Environment

- Authored on Python 3.7.4–3.7.7 (Jupyter) with TensorFlow 2.x + `tensorflow_addons`,
  and partly on Google Colab (`Heston Hyperparameter*`, `SABR Hyperparameter*`,
  several `Other/` and BSM notebooks carry Colab metadata / badges).
- Libraries in use: `numpy`, `pandas`, `scipy`, `matplotlib`/`pylab`, `seaborn`,
  `scikit-learn`, `tensorflow`, `tensorflow_addons`, `tensorflow_docs` (installed
  from git inside the notebooks), `tabulate`, `chaospy` (Sobol only),
  `pandas_datareader` (BSM-with-a-stock, Monte Carlo).
- **This container has none of them installed** (Python 3.11, no numpy/tensorflow,
  no Jupyter). Static inspection of the notebook JSON is the practical way to work
  here; parse with `json`/`nbformat` rather than shelling out to Jupyter.
- One notebook is TF 1.x (`..._(Antione_Final)_ipnb.ipynb`) — it is a deliberate
  historical artifact, not a bug to migrate.

## Working conventions

- **Preserve committed outputs.** Never strip outputs, never "clean" the notebook
  JSON wholesale, never bulk-reformat. A diff that rewrites execution counts or
  drops plots destroys the thesis results.
- **Edit notebook JSON surgically** — change the `source` array of the target cell
  and leave `outputs`, `execution_count`, and metadata alone. If an edit makes an
  output stale, note that in your reply instead of deleting it.
- Match the existing prose style: each code cell is preceded by a short markdown
  cell explaining it (British-inflected, informal, with the author's typos left
  as-is); section headings are bold-in-heading, e.g. `## **The model**`.
- Comments are lowercase `#` one-liners above the statement they describe; the
  larger analytic functions (`heston_call`, `haganLogNormalApprox`,
  `bsm_call_option`) carry `'''@var ...'''` docstrings. Follow whichever the
  surrounding cells use.
- Reference links are collected inside markdown cells under an "Inspirations:" or
  "LINKS:" list. Keep new references there.
- Dead/alternative code is kept in triple-quoted strings or commented out
  (e.g. `plt.savefig(...)` lines, the `StandardScaler` alternative). That is
  intentional; don't delete it.
- No linter, formatter, or test command exists. There is nothing to run to
  "verify" a change — verification means reading the notebook and, where the data
  allows, executing the cell.

## Git

- Work on the branch you were assigned; the default branch is `master`.
- Commit messages in this repo are short and descriptive of the content, not of
  the code change: `SABR Final (ELU)`, `Heston Hyper-parameter Tuning (ANN)`,
  `Update README.md`. Match that register.
- Notebooks are large (up to ~2.8 MB) because outputs are embedded. Expect big
  diffs; that is normal here.
