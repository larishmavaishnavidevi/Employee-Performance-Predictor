import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset we generated
df = pd.read_csv('employee_features.csv')

# 1. Check Class Balance: Are performance bands distributed fairly?
plt.figure(figsize=(8, 5))
sns.countplot(x='perf_band_next', data=df, palette='viridis')
plt.title('Distribution of Performance Bands')
plt.savefig('outputs/performance_distribution.png')
plt.show()

# 2. Correlation Heatmap: Which numeric features relate to each other?
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=['int64', 'float64']).drop(columns=['employee_id'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.savefig('outputs/correlation_heatmap.png')
plt.show()

# 3. Performance vs. Training: Does more training lead to higher bands?
plt.figure(figsize=(10, 6))
sns.boxplot(x='perf_band_next', y='training_hours', data=df)
plt.title('Training Hours by Performance Band')
plt.savefig('outputs/training_vs_performance.png')
plt.show()

print("EDA Complete! Check your 'outputs' folder for the graphs.")