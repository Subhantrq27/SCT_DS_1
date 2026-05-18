# ============================================================
# TASK 01 - House Price Prediction using Linear Regression
# SkillCraft Technology Internship | SCT_DS_1
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: LOAD THE DATASET
# ============================================================
print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

df = pd.read_csv('train.csv')  # Make sure train.csv is in the same folder

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

# ============================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Exploratory Data Analysis")
print("=" * 60)

print(f"\nBasic Statistics:")
print(df[['SalePrice', 'GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']].describe())

print(f"\nMissing values in key columns:")
key_cols = ['SalePrice', 'GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']
print(df[key_cols].isnull().sum())

# ============================================================
# STEP 3: FEATURE SELECTION & DATA CLEANING
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Feature Selection & Cleaning")
print("=" * 60)

# Select features matching task requirements:
# - Square footage  → GrLivArea (Above grade living area in sq ft)
# - Bedrooms        → BedroomAbvGr
# - Bathrooms       → FullBath + HalfBath (combined)

df['TotalBath'] = df['FullBath'] + (0.5 * df['HalfBath'])

features = ['GrLivArea', 'BedroomAbvGr', 'TotalBath']
target = 'SalePrice'

# Drop rows with missing values in selected columns
data = df[features + [target]].dropna()

print(f"Rows after cleaning: {len(data)}")
print(f"\nFeatures used:")
print("  - GrLivArea    → Square footage of living area")
print("  - BedroomAbvGr → Number of bedrooms")
print("  - TotalBath    → Total bathrooms (full + 0.5*half)")
print(f"\nTarget: SalePrice")

# ============================================================
# STEP 4: VISUALIZATION - EDA PLOTS
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Generating EDA Visualizations...")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('House Price - Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: SalePrice distribution
axes[0, 0].hist(data['SalePrice'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0, 0].set_title('Sale Price Distribution')
axes[0, 0].set_xlabel('Sale Price ($)')
axes[0, 0].set_ylabel('Count')

# Plot 2: Square footage vs Price
axes[0, 1].scatter(data['GrLivArea'], data['SalePrice'], alpha=0.4, color='coral', s=15)
axes[0, 1].set_title('Square Footage vs Sale Price')
axes[0, 1].set_xlabel('Living Area (sq ft)')
axes[0, 1].set_ylabel('Sale Price ($)')

# Plot 3: Bedrooms vs Price (boxplot)
data.boxplot(column='SalePrice', by='BedroomAbvGr', ax=axes[1, 0])
axes[1, 0].set_title('Bedrooms vs Sale Price')
axes[1, 0].set_xlabel('Number of Bedrooms')
axes[1, 0].set_ylabel('Sale Price ($)')
plt.sca(axes[1, 0])
plt.title('Bedrooms vs Sale Price')

# Plot 4: Correlation heatmap
corr = data.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 1],
            linewidths=0.5, square=True)
axes[1, 1].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA plots saved as 'eda_plots.png'")

# ============================================================
# STEP 5: TRAIN/TEST SPLIT
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Splitting Data (80% Train / 20% Test)")
print("=" * 60)

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ============================================================
# STEP 6: SCALE FEATURES
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# STEP 7: TRAIN THE MODEL
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Training Linear Regression Model")
print("=" * 60)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("Model trained successfully!")
print(f"\nModel Coefficients:")
for feat, coef in zip(features, model.coef_):
    print(f"  {feat:15s}: {coef:>12.2f}")
print(f"  {'Intercept':15s}: {model.intercept_:>12.2f}")

# ============================================================
# STEP 8: EVALUATE THE MODEL
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Model Evaluation")
print("=" * 60)

y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"\n{'Metric':<30} {'Value':>15}")
print("-" * 46)
print(f"{'Mean Absolute Error (MAE)':<30} ${mae:>14,.2f}")
print(f"{'Mean Squared Error (MSE)':<30} ${mse:>14,.2f}")
print(f"{'Root Mean Squared Error (RMSE)':<30} ${rmse:>14,.2f}")
print(f"{'R² Score':<30} {r2:>15.4f}")
print("-" * 46)
print(f"\nInterpretation:")
print(f"  R² = {r2:.4f} → The model explains {r2*100:.1f}% of price variance.")
print(f"  On average, predictions are off by ${mae:,.0f}")

# ============================================================
# STEP 9: RESULT VISUALIZATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Generating Result Visualizations...")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Linear Regression - Model Results', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted
axes[0].scatter(y_test, y_pred, alpha=0.5, color='steelblue', s=20)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Price ($)')
axes[0].set_ylabel('Predicted Price ($)')
axes[0].set_title('Actual vs Predicted Prices')
axes[0].legend()
axes[0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0].transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Residuals
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.5, color='coral', s=20)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1.5)
axes[1].set_xlabel('Predicted Price ($)')
axes[1].set_ylabel('Residual (Actual - Predicted)')
axes[1].set_title('Residuals Plot')

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("Result plots saved as 'model_results.png'")

# ============================================================
# STEP 10: SAMPLE PREDICTIONS
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Sample Predictions")
print("=" * 60)

sample = pd.DataFrame({
    'GrLivArea':     [1500, 2000, 2500, 3000],
    'BedroomAbvGr':  [3,    3,    4,    5   ],
    'TotalBath':     [2,    2.5,  3,    3.5 ]
})

sample_scaled = scaler.transform(sample)
sample_preds  = model.predict(sample_scaled)

print(f"\n{'SqFt':>6} | {'Bedrooms':>8} | {'Bathrooms':>9} | {'Predicted Price':>15}")
print("-" * 48)
for i, row in sample.iterrows():
    print(f"{int(row['GrLivArea']):>6} | {int(row['BedroomAbvGr']):>8} | {row['TotalBath']:>9.1f} | ${sample_preds[i]:>14,.0f}")

print("\n" + "=" * 60)
print("TASK 01 COMPLETE!")
print("=" * 60)
print("\nFiles generated:")
print("  eda_plots.png     --> EDA visualizations")
print("  model_results.png --> Actual vs Predicted & Residuals")
print("\nNext steps:")
print("  1. Push this code to GitHub as: SCT_DS_1")
print("  2. Post on LinkedIn about what you built!")
print("=" * 60)
