# Data

`data/synthetic/students.csv` is generated, not committed:

```bash
fedpriv data                       # default: 20 schools, ~6,000 students
fedpriv data --n-clients 100 --label-skew 1.0 --out-dir data/synthetic
```

`fedpriv train` and `fedpriv experiment` generate the default dataset
automatically on first use. Every record is synthetic; no real student data is
used or distributed. See `fedpriv/data/synthetic.py` for the generative model
and its heterogeneity knobs.
