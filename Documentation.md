# Forecasting hourly PM₂.₅ with an echo state network

Dorian Charbulák

Technical report  ·  Aotizhongxin, Beijing  ·  December 2026

Given the observations available at hour $p_t$, how accurately can a fixed recurrent network predict each of the next 24 hourly PM₂.₅ concentrations? A single reservoir summarizes the observation history. A linear readout uses this state and the latest measurements to issue the full forecast immediately. No future weather observations are supplied.

The selected 30-unit network has a mean absolute error (MAE) of **34.037 µg/m³** across the 24 forecast hours. Repeating the latest PM₂.₅ measurement gives **37.743 µg/m³** on the same validation windows. Persistence is slightly better one hour ahead, while the ESN reduces the 24-hour error by 4.728 µg/m³. The configuration table and both figures come from [EchoStateNetwork.ipynb](EchoStateNetwork.ipynb).

### Observations and missing hours

The Aotizhongxin file in the UCI Beijing Multi-Site Air Quality dataset covers 1 March 2013 through 28 February 2017 [1]. Each of its 35,064 rows represents one hour. The model uses 13 numeric inputs.

| Input group | Variables in notebook order |
| --- | --- |
| Calendar (3) | Month, day of month, hour |
| Air quality (5) | PM₂.₅, SO₂, NO₂, CO, O₃ |
| Weather (5) | Temperature, pressure, dew point, rainfall, wind speed |

After removing the ID, year, PM₁₀, wind direction and station fields, the notebook discards rows with a missing value in any retained field. This leaves 31,884 complete rows. Simply joining those rows could turn a three-hour gap into one reservoir update or mislabel the value after a gap as a one-hour target. The original row indices retain the hourly clock. A difference greater than one starts a new block, with a fresh state and targets drawn only from that block.

### Which hours become training examples?

For a block of L consecutive hours numbered 0 through L − 1, the first 19 inputs warm up the reservoir. Forecast origins run from 19 through L − 25, inclusive, giving L − 43 forecasts with all 24 targets available. The minimum block length is 53 hours, which gives ten forecast origins. In the first 74-hour block, origin 19 uses labels 20–43 and the last origin, 49, uses labels 50–73.

Of 926 complete runs, 109 meet the length threshold. A seeded permutation (42) reserves ten whole blocks for validation. The other 99 contribute 8,832 training origins. Validation contains 758 origins. Neighbouring forecasts share many targets, so these 758 forecasts are dependent within each block, but **independent** on training data.

The random split measures performance on complete periods scattered across the four-year record. It also excludes shorter runs of available data, so it leaves open how well the model would work during frequent sensor outages.

[1] S. Chen. Beijing Multi-Site Air Quality. UCI Machine Learning Repository. <https://doi.org/10.24432/C5RK5G>.

## How the reservoir represents history

A GRU or LSTM learns gates that regulate the information carried forward in its hidden state. An ESN also carries a state from one hour to the next, but draws its input and recurrent weights once and freezes them. Different reservoir units respond to different mixtures of measurements. Two hours with the same current inputs can therefore produce different states when the preceding histories differ.

### One update, matrix orientation

```python
projected = X @ self.W_x.T
h = X.new_zeros(r_size)

for proj in projected:
    h = torch.tanh(proj + h @ self.W_h)
    hs.append(h)

bias = X.new_ones(X.shape[0], 1)
Z = torch.cat([bias, X, hs], dim=1)
return Z[washout:]
```

The notebook uses $x_t$ for the current input and $h_t$ for the reservoir state. The code stores each step as a one-dimensional tensor of shape (13,) or (r,). The equations display these as rows to show which axes contract. The state starts at zero before the first reading in every block.

$$
h_t=\tanh\!\left(x_t W_x^{\mathsf{T}}+h_{t-1}W_h\right),\qquad h_{-1}=0.
$$

$$
(1\!\times\!13)(13\!\times\!r)\;+\;(1\!\times\!r)(r\!\times\!r)\;\longrightarrow\;1\!\times\!r.
$$

Each of the r rows of Wₓ contains 13 input weights for one unit. Each column of Wₕ gathers contributions from all r previous activations into one new activation. For a block, X has L − 24 rows. `X @ W_x.T` projects them together. The subsequent loop over hours is necessary because the next state depends on the state just computed. There is no learned gate or output feedback.

### Why scale the reservoir weights?

```python
rho = torch.linalg.eigvals(self.W_h).abs().max()
self.W_h = self.W_h * (scale / rho)
```

$$
\rho_0=\max_i|\lambda_i(W_{\rm raw})|,\qquad W_h=\frac{\rho_{\rm target}}{\rho_0}\,W_{\rm raw}.
$$

The code draws both dense weight matrices from a uniform distribution on [0, 1). The first three configurations use the recurrent weights as drawn. Later runs rescale the matrix to a chosen spectral radius. Multiplying the matrix by a scalar scales each eigenvalue by the same factor. A small target radius weakens the feedback from the previous hour, leaving the current inputs to account for more of the state update.

Washout handles the artificial zero start. All 19 warm-up hours update the reservoir. The first scored state includes the input at index 19 and predicts the concentration at indices 20 through 43.

At 64 units and seed 45, a target radius of 0.001 gave the lowest mean MAE among the tested radii. The unscaled matrix gave the lowest error specifically at +24 h. The experiment used mean MAE to choose which setting to carry forward.

### Why standardize before applying tanh?

```python
# standardize
mean = data.mean()
std = data.std(ddof=0).replace(0, 1.0)
scaled_data = (data - mean) / std
```

$$
x_{t,j}=(v_{t,j}-\mu_j)/\sigma_j,\qquad \tanh^{\prime}(a)=1-\tanh^2(a).
$$

Pressure near 1,023 hPa and CO in the hundreds enter the same weighted sum as wind speed near 4 m/s. Large sums drive tanh toward ±1, where different inputs yield nearly identical activations. In the selected reservoir, 100.00% of 264,960 post-washout training activations had |h| > 0.99 with raw inputs, versus 20.46% after standardization. The notebook uses a population standard deviation and substitutes 1 for a zero scale. PM₂.₅ targets stay in µg/m³.

## Fitting 24 horizons in one linear solve

At forecast origin t, the readout sees a constant 1, the 13 current inputs and the r reservoir activations. The constant learns an offset. The direct input path lets the model use the latest PM₂.₅ reading even if the reservoir has compressed away its precise value. Each output column corresponds to one lead time.

$$
z_t=[\,1,\;x_t,\;h_t\,]\in\mathbb{R}^{1\times d},\quad d=1+13+r;\qquad y_t=[\,p_{t+1},\ldots,p_{t+24}\,].
$$

Here pₜ denotes measured PM₂.₅. Stack the retained origins across training blocks in the same order in Z and Y. Below, t₁ and tₙ denote the first and last stacked origins. Indexing the rows by origin makes the alignment between inputs and future targets explicit.

$$
Z = \begin{bmatrix}
1 & x_{t_1} & h_{t_1} \\
\vdots & \vdots & \vdots \\
1 & x_{t_N} & h_{t_N}
\end{bmatrix}
$$

$$
Y = \begin{bmatrix}
p_{t_1+1} & \cdots & p_{t_1+24} \\
\vdots & \ddots & \vdots \\
p_{t_N+1} & \cdots & p_{t_N+24}
\end{bmatrix}
$$

| Tensor | Selected model | What the axes count |
| --- | --- | --- |
| Z | 8,832 × 44 | Training origins × (1 + 13 + 30 features) |
| Y | 8,832 × 24 | Same origins × future hours |
| W_out | 44 × 24 | Features × forecast horizons |
| Z_val W_out | 758 × 24 | Validation origins × future hours |

### Multi-target ridge regression

$$
\min_W\;\|ZW-Y\|_F^2+\lambda\|PW\|_F^2,\qquad P=\mathrm{diag}(0,1,\ldots,1).
$$

$$
(Z^{\mathsf{T}}Z+\lambda P)\,W_{\rm out}=Z^{\mathsf{T}}Y,\qquad(44\!\times\!44)(44\!\times\!24)=44\!\times\!24.
$$

```python
P = torch.eye(Z.shape[1], dtype=Z.dtype, device=Z.device)
P[0, 0] = 0
W_out = torch.linalg.solve(Z.T @ Z + lam * P, Z.T @ Y)
```

ZᵀZ sums feature products over all origins. A column of ZᵀY sums products between those features and one horizon’s target. The 24 right-hand sides share one 44 × 44 coefficient matrix, so a single factorization fits 24 sets of coefficients. Ridge shrinks the 43 non-bias coefficients in each column. The loss is separable across horizons. There is no explicit constraint forcing successive predictions to agree.

At evaluation, negative predictions are clipped to zero. Neither fitting nor forecasting feeds a prediction back as an input.

$$
\hat y_{t,k}=\sum_{j=1}^{44}z_{t,j}(W_{\rm out})_{j,k},\qquad k=1,\ldots,24.
$$

For example, column 6 contains the 44 coefficients for PM₂.₅ six hours ahead. Applying that column to the row for hour t gives one scalar. Applying all columns to the same row gives the entire trajectory. Across the 24 horizons the model fits 1,056 (44 x 24) readout coefficients, including 24 intercepts.

## Which settings worked best?

I tuned one group of settings at a time. Within each group, I compared validation MAE averaged across all 24 lead times and carried the lowest-scoring setting into the next group. This gives a sequence of decisions on one validation split. Interactions between settings outside that sequence remain untested.

| Run | Seed | Units | Recurrent radius | Ridge λ | MAE +1 | MAE +6 | MAE +12 | MAE +24 | Mean MAE | Pooled RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 · Persistence | — | — | — | — | 9.854 | 29.145 | 40.311 | 51.293 | 37.743 | 51.904 |
| C1 · base config | 42 | 64 | Unscaled | 0.5 | 9.901 | 27.236 | 36.929 | 46.019 | 34.709 | 46.344 |
| C2 · seed 43 | 43 | 64 | Unscaled | 0.5 | 9.891 | 27.255 | 36.902 | 46.074 | 34.719 | 46.365 |
| C3 · seed 45 | 45 | 64 | Unscaled | 0.5 | 9.909 | 27.242 | 36.883 | 46.061 | 34.707 | 46.350 |
| C4 · spectral radius .9 | 45 | 64 | 0.9 | 0.5 | 10.018 | 27.300 | 37.320 | 47.358 | 35.128 | 46.837 |
| C5 · spectral radius .1 | 45 | 64 | 0.1 | 0.5 | 9.876 | 26.735 | 36.124 | 46.973 | 34.477 | 46.238 |
| C6 · spectral radius .001 | 45 | 64 | 0.001 | 0.5 | 9.859 | 26.653 | 35.996 | 46.989 | 34.420 | 46.190 |
| C7 · r_size 128 | 45 | 128 | 0.001 | 0.5 | 9.949 | 26.942 | 36.166 | 46.929 | 34.358 | 46.169 |
| C8 · r_size 16 | 45 | 16 | 0.001 | 0.5 | 9.906 | 26.645 | 36.331 | 46.488 | 34.342 | 46.361 |
| C9 · r_size 30 | 45 | 30 | 0.001 | 0.5 | 9.911 | 26.350 | 35.553 | 46.564 | 34.038 | 45.969 |
| C10 · λ .1 | 45 | 30 | 0.001 | 0.1 | 9.912 | 26.350 | 35.548 | 46.565 | 34.037 | 45.967 |

All errors are in µg/m³. Each horizon column averages absolute errors over 758 origins. Mean MAE averages all 18,192 absolute errors (758 × 24). Pooled RMSE squares those same errors, takes their mean, then takes the square root. C0 repeats the last observed concentration at every lead.

1. **Seed (C1–C3).** With 64 units, unscaled recurrent weights and λ = 0.5, seed 45 gave the lowest mean MAE (34.707). Seed 42 was close at 34.709. I kept seed 45 for the remaining runs.
2. **Spectral radius (C3–C6).** At seed 45, rescaling to 0.9 increased mean MAE to 35.128. Reducing the radius to 0.1 and then 0.001 lowered it to 34.477 and 34.420. I carried 0.001 forward.
3. **Reservoir size (C6–C9).** At radius 0.001, I compared 64, 128, 16 and 30 units. The 30-unit reservoir had the lowest mean MAE (34.038). The 16-unit reservoir had a slightly better +24 h score.
4. **Ridge penalty (C9–C10).** With 30 units, lowering λ from 0.5 to 0.1 brought mean MAE from 34.038 to 34.037. C10 is the configuration used in the figures. The difference between the two penalties is small.

### What changed with a 19-hour washout?

Of the washout lengths I tried, 19 hours gave the lowest mean MAE. To quantify the change from 20 hours, I reran C10 with the same seed, recurrent radius, ridge penalty and block-split seed. Both lengths retained the same 109 blocks. Using 19 hours adds the forecast at index 19 in every block, giving 99 more training origins and ten more validation origins.

| Washout | Minimum block length | Training origins | Validation origins | MAE +1 | MAE +6 | MAE +12 | MAE +24 | Mean MAE | Pooled RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 h | 54 h | 8,733 | 748 | 9.897 | 26.332 | 35.707 | 46.615 | 34.124 | 46.077 |
| 19 h | 53 h | 8,832 | 758 | 9.912 | 26.350 | 35.548 | 46.565 | **34.037** | **45.967** |

Over each run’s full validation set, shortening washout lowered mean MAE by 0.087 µg/m³. On just the 748 validation origins common to both runs, mean MAE was 34.111 with a 19-hour washout and 34.124 with 20 hours. The ten additional validation origins therefore account for most of the difference in the full-set scores.

## Validation forecasts

![Mean absolute error by forecast horizon for C10 and persistence](figures/validation-mae.png)

*Figure 1. Each point averages one lead time over the same 758 validation origins. Blue shows C10 and the dashed orange line shows persistence.*

At +1 h, the latest reading is already a strong forecast (MAE 9.854, compared with 9.912 for C10). By +12 h, the ESN reduces MAE from 40.311 to 35.548. The gap remains at +24 h, where the corresponding errors are 51.293 and 46.565. All 24 predictions use the same forecast origin, so the rise with lead time occurs even without feeding earlier predictions back into the model.

![Observed and forecast PM₂.₅ for validation origins 75, 130 and 1](figures/validation-windows.png)

*Figure 2. C10 forecasts at zero-based validation indices 75, 130 and 1, from top to bottom. Each panel has its own vertical scale.*

The middle panel shows why a one-hour score can hide a poor forecast for the rest of the day. At +1 h the model predicts 176.4 µg/m³ and the station records 182. By +4 h the concentration has fallen to 61 while the model still predicts 169.3. Over the whole window the MAE is 140.48 µg/m³. The top and bottom examples have window MAEs of 10.39 and 17.36 respectively.
