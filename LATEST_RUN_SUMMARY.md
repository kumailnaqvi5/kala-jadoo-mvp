# Latest Run Summary

For teammates without terminal/code access — refresh this GitHub page after being told a new run finished and pushed.

**Last updated:** 2026-11-27 23:47
**Dataset:** `practice_data/classification_sample.csv`  
**Target column:** `target`  
**Task:** classification

## Model comparison (cross-validated score, best first)

- Ensemble (RF + GB): 0.965
- Gradient Boosting: 0.962
- Random Forest: 0.959

## Why we picked this model (read this out to judges)

We compared Random Forest, Gradient Boosting, and a soft-voting ensemble of both (plus a Logistic Regression baseline at 0.974 accuracy) using 5-fold cross-validation on the training set only. Ensemble (RF + GB) scored highest (0.965 vs 0.962 F1 for the runner-up), so we selected it. Hyperparameters were tuned via grid search over the same cross-validation, never against the validation or test sets, to avoid overfitting to any single split.

## Top features driving the prediction

- worst concave points
- compactness error
- mean compactness
- mean smoothness
- radius error

## Where it gets it wrong (for Q&A)

```
    mean radius  mean texture  mean perimeter  mean area  mean smoothness  mean compactness  mean concavity  mean concave points  mean symmetry  mean fractal dimension  radius error  texture error  perimeter error  area error  smoothness error  compactness error  concavity error  concave points error  symmetry error  fractal dimension error  worst radius  worst texture  worst perimeter  worst area  worst smoothness  worst compactness  worst concavity  worst concave points  worst symmetry  worst fractal dimension
73        13.80         15.79           90.43      584.1          0.10070           0.12800         0.07789              0.05069         0.1662                 0.06566        0.2787         0.6205            1.957       23.35          0.004717            0.02065          0.01759              0.009206        0.012200                 0.003130         16.57          20.86           110.30       812.4           0.14110            0.35420          0.27790               0.13830          0.2589                  0.10300
38        14.99         25.20           95.54      698.8          0.09387           0.05131         0.02398              0.02899         0.1565                 0.05504        1.2140         2.1880            8.077      106.00          0.006883            0.01094          0.01818              0.019170        0.007882                 0.001754         14.99          25.20            95.54       698.8           0.09387            0.05131          0.02398               0.02899          0.1565                  0.05504
81        13.34         15.86           86.49      520.0          0.10780           0.15350         0.11690              0.06987         0.1942                 0.06902        0.2860         1.0160            1.535       12.96          0.006794            0.03575          0.03980              0.013830        0.021340                 0.004603         15.53          23.19            96.66       614.9           0.15360            0.47910          0.48580               0.17080          0.3527                  0.10160
```
