1. Perform data loading and basic inspection to understand dataset structure, types, and summary
for multivariate datasets.

```python
import pandas as pd

df = pd.read_csv("ames_housing.csv")
na = df.isna().sum()

sections = [
    ("FIRST 5 ROWS", df.head()),
    ("LAST 5 ROW", df.tail()),
    ("DATASET SHAPE", f"Rows: {df.shape[0]} Columns: {df.shape[1]}"),
    ("DATA TYPES", df.dtypes),
    ("COLUMN COUNTS BY DATA TYPE", df.dtypes.value_counts()),
    ("DATASET INFORMATION", None),
    ("SUMMARY STATISTICS", df.describe().T),
    ("MISSING VALUES", na[na > 0]),
]

for i, (title, data) in enumerate(sections, 1):
    print(f"{'=' * 55}\n{i}. {title}")
    df.info() if data is None else print(data)
```

2. Clean a dataset by handling missing values, noise, and inconsistencies.

```python
import pandas as pd

df = pd.read_csv("ames_housing.csv")
dups = df.duplicated().sum()

print(f"BEFORE CLEANING\nShape: {df.shape}\nMissing values: {df.isna().sum().sum()}\nDuplicate rows: {dups}")

df = df.drop_duplicates()
bad1 = (df["GarageArea"] > 0) & (df["GarageCars"] == 0)
bad2 = (df["TotalBsmtSF"] > 0) & (df["BsmtQual"].isna())
df.loc[bad1, "GarageCars"] = 1
df.loc[bad2, "TotalBsmtSF"] = 0

num_cols = df.select_dtypes(include="number").columns

print(f"\n[1] Duplicate rows removed: {dups}")
print(f"[2a] Garage rows fixed: {bad1.sum()}")
print(f"[2b] Basement rows fixed: {bad2.sum()}")

for col in df.columns[df.isna().any()]:
    df[col] = df[col].fillna(df[col].median() if col in num_cols else df[col].mode()[0])

print(f"\nAFTER CLEANING\nShape: {df.shape}\nMissing values: {df.isna().sum().sum()}")
```

3. Apply data transformation techniques such as normalization and scaling.

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

features = ["GrLivArea", "LotArea", "TotalBsmtSF", "GarageArea"]
X = pd.read_csv("ames_housing.csv")[features]
X = X.fillna(X.median())

stages = [
    ("BEFORE TRANSFORMATION", X),
    ("\nAFTER MIN-MAX NORMALIZATION", MinMaxScaler().fit_transform(X)),
    ("\nAFTER Z-SCORE STANDARDIZATION", StandardScaler().fit_transform(X)),
]

for title, data in stages:
    stats = pd.DataFrame(data, columns=features).describe().loc[["min", "max", "mean", "std"]]
    print(f"{title}\n{stats}")
```

4. Construct new features from existing attributes to improve data representation.

```python
import pandas as pd

df = pd.read_csv("ames_housing.csv")

df["TotalSF"] = df[["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1)
df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
df["TotalBath"] = df["FullBath"] + df["BsmtFullBath"] + 0.5 * (df["HalfBath"] + df["BsmtHalfBath"])
df["TotalPorchSF"] = df[["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]].sum(axis=1)
df["HasGarage"] = (df["GarageArea"] > 0).astype(int)

groups = [
    ("NEW FEATURES:", ["TotalSF", "HouseAge", "TotalBath", "TotalPorchSF", "HasGarage"]),
    ("\nORIGINAL FEATURES:", ["1stFlrSF", "2ndFlrSF", "TotalBsmtSF", "FullBath", "GarageArea"]),
]

for title, cols in groups:
    corr = df[cols + ["SalePrice"]].corr()["SalePrice"].round(2).sort_values(ascending=False)
    print(f"{title}\n{corr}")
```

5. Perform exploratory data analysis to identify patterns and trends in a dataset.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("ames_housing.csv")
price = df["SalePrice"]
sns.set_style("whitegrid")

print(f"Skewness: {round(price.skew(), 3)}\nMean: {round(price.mean(), 2)}\nMedian: {round(price.median(), 2)}")

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
sns.histplot(price, kde=True, ax=ax[0, 0]).set(title="SalePrice Distribution")
sns.boxplot(data=df, x="OverallQual", y="SalePrice", ax=ax[0, 1]).set(title="Price by Quality")
sns.scatterplot(data=df, x="GrLivArea", y="SalePrice", ax=ax[1, 0]).set(title="Area vs Price")
df.groupby("HouseStyle")["SalePrice"].mean().sort_values().plot(
    kind="bar", ax=ax[1, 1], title="Average Price by House Style"
)

plt.tight_layout()
plt.show()

print(
    "\nObservations:\n"
    "1. SalePrice is right-skewed.\n"
    "2. Higher quality increases price.\n"
    "3. Price increases with living area.\n"
    "4. House styles have different average prices."
)
```

6. Compute descriptive statistics such as mean, median, variance, and standard deviation.

```python
import pandas as pd

df = pd.read_csv("ames_housing.csv")
line = "-" * 55

for c in ["SalePrice", "GrLivArea", "LotArea", "TotalBsmtSF", "YearBuilt"]:
    s = df[c]
    print(
        f"{line}\n{c.upper()}\n{line}\n"
        f"Count: {s.count()}\nMean: {round(s.mean(), 2)}\nMedian: {round(s.median(), 2)}\n"
        f"Variance: {round(s.var(), 2)}\nStd Dev: {round(s.std(), 2)}\n"
        f"Min: {s.min()}\nMax: {s.max()}\n"
        f"Skewness: {round(s.skew(), 3)}\nKurtosis: {round(s.kurt(), 3)}\n"
    )

zoning = df.groupby("MSZoning")["SalePrice"].agg(["mean", "median", "count"]).round(2)
print(f"Average price by zoning:\n{zoning}")
```

7. Visualize data using histograms, boxplots, and scatter plots to interpret distributions.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("ames_housing.csv")
sns.set_style("whitegrid")

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

for i, col in enumerate(["SalePrice", "GrLivArea"]):
    sns.histplot(df[col], bins=40, kde=True, ax=ax[0, i]).set(title=f"Histogram: {col}")

sns.boxplot(x=df["GrLivArea"], ax=ax[1, 0]).set(title="Boxplot: GrLivArea")
sns.boxplot(data=df, x="OverallQual", y="SalePrice", ax=ax[1, 1]).set(title="Price by Quality")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="GrLivArea", y="SalePrice", hue="OverallQual").set(title="GrLivArea vs SalePrice")
plt.show()
```

8. Analyse relationships between variables using correlation and covariance.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

cols = ["SalePrice", "OverallQual", "GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "1stFlrSF"]
X = pd.read_csv("ames_housing.csv")[cols]
corr_mat = X.corr()

print(f"COVARIANCE MATRIX\n{X.cov().round(0)}")
print(f"\nCORRELATION MATRIX\n{corr_mat.round(3)}")
print(f"\nCorrelation with SalePrice:\n{corr_mat['SalePrice'].drop('SalePrice').sort_values(ascending=False).round(3)}")

sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0).set(title="Correlation Heatmap")
plt.tight_layout()
plt.show()
```
