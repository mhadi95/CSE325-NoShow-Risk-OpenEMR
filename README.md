# No-Show Risk Module for OpenEMR (CSE325 Assignments 3 and 4)

Group: Muhammad Hadi (FA23-BSE-065), Muhammad Hamza Sajid (FA23-BSE-066)

Python simulation of the OpenEMR booking workflow with the AI no-show risk module.
V1 (tag `a3-final`) is the Assignment 3 module, rebuilt from the Assignment 3 report because
the original code was not kept. V2 (tag `a4-final`) is the Assignment 4 improvement.

## Run steps
```
pip install -r requirements.txt
python -m training.train            # rule weights + model gb-1.0.0 (seed 42)
python -m pytest -q                 # Assignment 3 suite TC-01 to TC-39 (+ TC-40.. on a4-final)
python -m evaluation.a3_eval        # A3 harness: R2 vs model on the fixed test period
```
On `a4-final` also:
```
python -m training.train_v2         # model gb-1.1.0
python -m evaluation.a4_compare     # V0, V1, V2 on the new test set -> evaluation/a4_results.csv
```
Dataset: Medical Appointment No Shows (Kaggle, 2016), data/noshow.csv,
SHA-256 9132d3e7d0246617df9041d3764f20ad6f08e7b0d9f0997fa254fc5e52eda27d.
