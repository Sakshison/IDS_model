# Network Intrusion Detection: Comparing Six ML Classifiers on KDD Cup 1999

Compares six classical machine learning models for detecting network attacks, using the KDD Cup 1999 (10%) dataset.
Cleaned-up re-implementation of the experiments in our paper *Comparative Study of Intrusion Detection Systems Using ML* (Springer, ICICC 2025, co-authored): https://link.springer.com/chapter/10.1007/978-981-96-7134-2_29
Numbers differ from the paper because this version removes duplicate records, splits before fitting and reports macro-F1

## Problem
An intrusion detection system (IDS) must label each network connection as normal traffic or one of four attack types.
Missing a real attack costs far more than a false alarm, so accuracy alone is not enough. This project reports
precision, recall and macro-F1 per model.

## Dataset
KDD Cup 1999, 10% subset: 494,021 connection records, 41 features, 23 raw labels.
Raw labels are grouped into the 5 standard classes:

| Class | Meaning | Examples |
|---|---|---|
| Normal | legitimate traffic | |
| DoS | denial of service | smurf, neptune, back |
| Probe | scanning and surveillance | ipsweep, portsweep, nmap |
| R2L | unauthorized remote access | guess_passwd, warezclient |
| U2R | privilege escalation | buffer_overflow, rootkit |

## Approach
1. **De-duplicate.** 70.5% of the raw records are exact duplicates (348,435 of 494,021). Left in, they appear in both
   the training and test sets and inflate scores. 145,586 unique records remain.
2. **Stratified 70/30 split before any fitting**, so rare classes (U2R has only 52 records) appear in both sets.
3. **Pipeline per model.** One-hot encoding of `protocol_type`, `service`, `flag`, standard scaling of the numeric
   features, then the classifier. The scaler and encoder are fitted on training data only, so nothing leaks.
4. **All 41 features** are used.
5. **Metrics:** accuracy, macro precision, macro recall, macro-F1, training time and prediction time.

Models: Logistic Regression, SVM (RBF kernel), Gaussian Naive Bayes, Random Forest, Decision Tree, KNN (k=5).

## Results (test set: 43,676 unique records)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train (s) | Predict (s) |
|---|---|---|---|---|---|---|
| Random Forest | 0.9993 | 0.9965 | 0.9244 | **0.9538** | 3.1 | 0.2 |
| Decision Tree | 0.9990 | 0.9139 | 0.8996 | 0.9062 | 2.5 | 0.1 |
| KNN | 0.9984 | 0.9526 | 0.8540 | 0.8819 | 0.2 | 10.3 |
| Logistic Regression | 0.9967 | 0.9461 | 0.8485 | 0.8806 | 60.8 | 0.1 |
| SVM (RBF) | 0.9972 | 0.7873 | 0.7745 | 0.7808 | 3.4 | 3.7 |
| Naive Bayes | 0.6265 | 0.4540 | 0.6803 | 0.3229 | 0.4 | 0.3 |

Timings are from one run on my laptop (Python 3.8, scikit-learn 1.3.2), so treat them as relative, not absolute.

![Accuracy vs macro-F1](results/model_comparison.png)
![Training time](results/training_time.png)
![Confusion matrix of the best model](results/confusion_matrix_best.png)

**Key findings**
- Random Forest is the best overall model. It scores near-perfect on Normal, DoS and Probe, and 0.98 F1 on R2L.
- Its weak spot is U2R: recall is 0.67 on only 15 test examples, so that figure is unstable.
- Accuracy hides this. Every model except Naive Bayes scores above 99.6% accuracy, but macro-F1 ranges from
  0.78 to 0.95 because it weights the rare classes equally.
- KNN trains almost instantly but is slow at prediction time, since it compares each test record to the whole training set.
- Naive Bayes performs poorly because its Gaussian assumption does not fit one-hot and heavy-tailed features.

## Limitations
- KDD Cup 1999 is old and does not reflect modern traffic, so these results do not show how a model would perform on a live network.
- U2R (52 records) and R2L (999 records) are very small classes, so their scores vary a lot between splits.
- The SVM is trained on a stratified 30,000-record subset because RBF-SVM training time grows quickly with data size.
  Its lower score partly reflects that.
- One train/test split, no hyperparameter tuning and no cross-validation.
- Logistic Regression hit the 1,000-iteration limit without fully converging (scikit-learn ConvergenceWarning). Its score is stable, but a higher `max_iter` or a different solver should be tested.

## Future work
- Repeat the experiment on NSL-KDD, which removes the duplicate-record problem (train on KDDTrain+, test on KDDTest+ and the harder KDDTest-21).
- Add 5-fold stratified cross-validation and hyperparameter tuning.
- Handle class imbalance explicitly (class weights or resampling) and re-check U2R recall.

## Run it
```bash
pip install -r requirements.txt
python ids_rewrite.py --data kddcup.data_10_percent_corrected --out results
```
Download the dataset from the UCI KDD archive (`kddcup.data_10_percent.gz`) and unzip it. Do not commit the data file to the repo.
Source: UCI KDD Archive, KDD Cup 1999 data.