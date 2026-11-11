# Life Expectancy – What Drives It, and Can We Predict It?

Master's group project (Applied Multivariate Analysis, Hochschule München) · 3 students · Python

**Question:** Which socio-economic and health factors explain differences in life expectancy between countries, and how well can we predict it?

**Data:** [WHO Life Expectancy – Updated](https://www.kaggle.com/datasets/lashagoch/life-expectancy-who-updated) (Kaggle), ~180 countries, 2000–2015

## Approach
1. **EDA:** plausibility checks, distributions, correlation heatmap, and regional and development-status comparisons
2. **PCA + K-Means:** two components explain ~62% of the variance; three country clusters
3. **Preprocessing**
   - removed leakage variables (infant, under-five and adult mortality, r > 0.9 with the target)
   - removed multicollinear features via VIF
   - Yeo-Johnson transformation inside the pipeline, after the train/test split
   - restricted to a single year (2015), because panel data violate the independence assumption
4. **Modeling:** Ridge regression, GAM (splines), Random Forest and XGBoost on a train/test split (143 / 36 countries)

## Results
| Model | R² (test) | RMSE (years) |
|---|---|---|
| **Random Forest** | **0.86** | **2.98** |
| XGBoost | 0.82 | 3.29 |
| Ridge | 0.82 | 3.37 |
| GAM | 0.81 | 3.44 |

- Random Forest performed best. This suggests non-linear interactions between features (e.g. GDP × schooling).
- The most important feature was **schooling** (~33% of Random Forest importance). Vaccination rates and HIV incidence also mattered.

## My contribution
I was responsible for **data preprocessing and modeling**: removing leakage variables, VIF-based feature selection, the transformation pipeline, and training and evaluating the regression models.

## Files
- `Lebenserwartung-AMA-Modularbeit.ipynb`: full analysis (comments in German)
