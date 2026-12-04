> **Topic: Echo State Networks for Multivariate Time-Series Forecasting**
 > 
> The goal of this project is to implement ESNs for multivariate time-series forecasting and evaluate based on different configurations, prediction length and reservoir seeds.
 > 
> I will use the publicly available **Beijing Multi-Site Air Quality dataset**, which contains hourly air pollution measurements and meteorological variables, including temperature, humidity, pressure, and wind conditions.
> 
> The task is to predict future PM2.5 concentrations from historical measurements using an ESN with a randomly initialized recurrent reservoir and a trained linear readout.
> 
> The experiments will investigate:
> 
> - Forecasting accuracy at different prediction horizons (e.g. 1, 6, 24, and 72 hours).
> 
> - The effect of reservoir size and spectral radius on prediction performance.
> 
> - Variability across different random reservoir initializations.
 > 
> The project will be implemented in Python using PyTorch, and evaluated using MAE and RMSE (logarithmic no because I want to penalise absolute, not relative error.)