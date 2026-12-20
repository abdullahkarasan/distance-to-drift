# Distance to Drift for Financial Boundary Monitoring

Code for the paper by Abdullah Karasan and Gerhard-Wilhelm Weber.

## Steps

```
pip install -r requirements.txt
python download_data.py   # writes dd_data/
python analysis.py        # writes the tables to results/
python figures.py         # writes the figures to results/
```

Equity prices come from CRSP through WRDS. Set `WRDS_USERNAME` and `WRDS_PASSWORD` as environment variables before running `download_data.py`. Cryptocurrency prices come from Yahoo Finance, and exchange rates and market indicators from FRED.

## Outputs

| File | Content |
|---|---|
| `samples.csv` | data description, alert results and diagnostics |
| `limit.csv` | boundary calibration |
| `prob.csv` | crossing probability calibration and ranking |
| `ttd.csv` | time to crossing |
| `fig_example.pdf`, `fig_limit.pdf`, `fig_prob.pdf` | paper figures |
