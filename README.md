# Induction Motor Fault Diagnosis (CS-415 Machine Learning Project)

Machine-learning pipeline that diagnoses eight induction-motor states (healthy + seven electrical and mechanical faults) from vibration and acoustic signals, using the University of Ottawa dataset (UOEMD-VAFCVS).

**Author:** Qasem Abdullah Alaliwai, King Faisal University
**Supervisor:** Prof. Alaa Sagheer

## Contents
- `motor_fault_diagnosis.ipynb`: the full code, run end to end with all outputs saved.

## What the notebook does
1. Loads the recordings (3 accelerometers + 1 microphone, 42 kHz).
2. Cuts them into non-overlapping 1 s windows (no downsampling).
3. Extracts 60 features: time-domain features and FFT band energies.
4. Trains Logistic Regression, SVM, and Random Forest on vibration, acoustic, and combined inputs.
5. Evaluates on whole held-out speeds and loads, so no recording appears in both training and test sets.
6. Reports accuracy, macro precision/recall/F1, confusion matrices, and a healthy-versus-faulty result.

## Main results
| Test | Best model | Accuracy |
|---|---|---|
| Unseen speed | Random Forest (vibration + acoustic) | 0.877 |
| Unseen load | Random Forest (vibration) | 0.401 |

## Dataset
The data is **not included** in this repository. Download it from the original source:

M. Sehri and P. Dumond, "University of Ottawa constant and variable speed electric motor vibration and acoustic fault signature dataset," *Data in Brief*, vol. 53, 2024, doi: 10.1016/j.dib.2024.110144.

Put the files in `[your data folder name]` next to the notebook, or change `DATA_DIR` in the first code cell.

## How to run
```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn
jupyter notebook motor_fault_diagnosis.ipynb
```
Then choose **Run All**. The feature-extraction cell needs about 1 GB of memory.

## Notes
- All outputs are already saved in the notebook, so it can be read directly on GitHub without the data.
