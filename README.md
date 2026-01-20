# Introduction

This is a homework assignment for an AI/ML class from UC Berkeley, 2025.  
Required Assignment 17.1

Final Jupyter Notebook: https://github.com/dshavoc/aiml-assignment-17.1/blob/master/assignment17_1.ipynb

# Overview

This assignment compares the effectiveness of several classifiers, including Logistic, K-Nearest Neighbor, Decision Tree, and Support Vector Machine with a radial basis kernel, against a Dummy classifier. The data set comes from several telemarketing campaigns of a bank marketing its financial products. This assignment follows a lite CRISP-DM process.

# Process

## Business Understanding

The client is a bank that wishes to predict whether a customer will purchase a financial product given their demographics and advertising campaign involvement.

## Understanding the Data

There are 10 numerical and 10 categorical features. There is no missing data, but some fields are assigned to 'unknown', etc.

![Histograms of Numerical Features](images/hist.png)

### Observations from the histogram
* `age` can be cropped.
* `pdays` can be dropped since it only describes 2% of the data. Otherwise, it could be converted to a bool `wasContacted` with a threshold.
* `job` could potentially be binned.
* `duration`, `campaign`, and `previous` deserve a closer look. They probably need to be cropped and logarithmically mapped.
* The classes `y` are imbalanced.
    * The data can be used to train as is with a classifier insensitive to imbalance, or
    * The data will have to be resampled to use on a classifier sensitive to imbalance.

### Action taken
1. Dropped top 2% of age
2. Dropped `pdays`
3. Resolve Missing/Unknown values:
    * In `marital`, replace 80 counts of 'unknown' with 'married', the most common column with ~25,000 counts.
    * In `default` column, replace 21% 'unknown' with 'no', the most common value with 79% representation.
    * In `housing` column, the classes are too close to assign, so remove all 72 'unknown' rows.

### Final Pair Plot
![Pair Plot](images/pair-plot.png)

The classes are not obviously separable from inspection of the pair plot. Perhaps a model can discriminate better than the naked eye.

## Feature Engineering

Three features stand out as having a skewed distribution: `duration`, `campaign`, and `previous`. This could be potentially solved with a simple log conversion, but I found QuantileTransformer while browsing the Scikit Learn documentation and am itching to try it!

The skewed features can be seen raw in the above pair plot. The following is a StandardScaler transform...

![Standard Scaler](images/scale.png)

and the following is the result of the Quantile Transformer.

![Quantile Transformer](images/qt.png)

The first preprocessor uses a Quantile Transformer on the skewed columns identified in the previous figures, [`duration`, `campaign`, `previous`], and a StandardScaler on the remainder of the numerical columns. A One-Hot Encoder is applied on all categorical features.

![Preprocessor 1](images/preproc1.png)

## Test/Train Split

The 70/30 split is done after the first preprocessor and before the model pipelines.

## Modeling

The data is fed to a collection of models to compare their performance.
The models consist of:

* Dummy classifier: most frequent value
* K-Neighbors Classifier
* Logistic Classifier
* Decision Tree
* Support Vector Machine with RBF kernel.

Three model runs are done in total. The models and their results are described in the following sections.

### Run 1: Default Hyperparameters

The first batch consists of a dummy / reference and four models with default hyperparameters:

**Run 1 Results**

|    model_name | train_time (s) | train_acc | test_acc |
| --            | --             | --        | --       |
|         Dummy |      0.001     |     0.895 |    0.892 |
|           KNN |      0.004     |     0.921 |    0.897 |
|      Logistic |      0.095     |     0.916 |    0.909 |
| Decision Tree |      0.202     |     1.000 |    0.890 |
|           SVC |     13.688     |     0.924 |    0.911 |

**Observations**
* The best model beat baseline by only 2%. That is unimpressive, but not surprising given how nebulous the pair plot was. Maybe tuning the model will improve accuracy.

### Run 2: Grid Search with 5-fold Cross Validation

The following specifies the models and their respective parameter grids:

``` Python
models = {
    'Dummy': (DummyClassifier(strategy='most_frequent'), {}),
    'KNN': (KNeighborsClassifier(),
            {'n_neighbors': [3, 5, 7, 10]}),
    'Logistic': (LogisticRegression(max_iter=1000),
                 {'C': [0.1, 1, 10]}),
    'Decision Tree': (DecisionTreeClassifier(),
                      {'min_impurity_decrease': [0.01, 0.02, 0.03, 0.05],
                       'max_depth': [10, 20, 30],
                       'min_samples_split': [0.05, 0.1, 0.2]}),
    'SVC': (SVC(coef0=1, kernel='rbf'), 
            {'C': [0.1, 1, 10],
             'gamma': [0.05, 0.1]})
}
```

**Run 2 Results**

* The following results are from the most accurate classifier
* The training time is an average per model trained

|    model_name       | train_time (s) | train_acc | test_acc |
| --                  | --             | --        | --       |
|          Dummy GSCV |      0.006     |   0.895   |   0.892  |
|            KNN GSCV |      0.009     |   0.917   |   0.900  |
|       Logistic GSCV |      0.096     |   0.916   |   0.909  |
|  Decision Tree GSCV |      0.029     |   0.895   |   0.892  |
|            SVC GSCV |     10.829     |   0.927   |   0.911  |

**Observations**
* Run 2 results are nearly identical to Run 1 results.

### Run 3: Re-engineer features

Since the performance of the first two runs disappointed, there are a few reasonable hypotheses:
1. The classes overlap so much that the accuracy can't be improved beyond a certain point
2. The feature engineering was sub-optimal.

Run 3 focuses on a second pass at feature engineering by removing some features that seem to add less value, as measured by cross-correlation, and generating 2nd-order polynomial features.

![Correlation Heat Map of Numerical Features](images/heatmap-numeric.png)

From the heat map, the best correlation with the output classifier `y` occurred with features [`duration`, `previous`, `emp.var.rate`, `euribor3m`, `nr.employed`], so the following features are dropped from the Run 3 data set: [`age`, `campagin`, `cons.price.idx`, `cons.conf.idx`].

To support polynomial feature generation, the numerical feature scaling is done in a preprocessing step, and a follow-on transformation is included in a model pipeline.

**Run 3 Preprocessor**

![Run 3 Preprocessor](images/preproc2.png)

**Run 3 Pipeline Column Transformation**

![Run 3 Pipeline Column Transformation](images/model2_pipeline_transform.png)

**Run 3 Pipeline using KNN model**

The third run uses the same models as the first two runs. The following shows the case where the active model is the K-Neighbors Classifier.

![Run 3 Pipeline using KNN model](images/model2_pipeline_w_KNN.png)

**Run 3 Results**

|             model_name | train_time (s) | train_acc | test_acc |
| --                     | --             | --        | --       |
|          Dummy GSCV PF |      0.0823    |   0.8954  |  0.8918  |
|            KNN GSCV PF |      0.0900    |   0.9205  |  0.9060  |
|       Logistic GSCV PF |      0.3349    |   0.9183  |  0.9112  |
|  Decision Tree GSCV PF |      0.1136    |   0.9060  |  0.9049  |
|            SVC GSCV PF |      8.7514    |   0.9413  |  0.9091  |

**Observations**
* Again, the results are nearly identical to Run 1 and Run 2.

## Next Steps
* Try resampling the data to improve the balance.
    * The large class can be sub-sampled.
    * The small class can be super-sampled, e.g. with SMOTE.
* Try clustering the data and training a different model for each cluster.
