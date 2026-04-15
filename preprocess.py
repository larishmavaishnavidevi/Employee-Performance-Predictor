import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# 1. Load data
df = pd.read_csv('employee_features.csv')
X = df.drop(columns=['perf_band_next', 'employee_id'])
y = df['perf_band_next']

# 2. Identify column types
cat_cols = X.select_dtypes(include=['object']).columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns

# 3. Create Preprocessing Pipelines
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')), # Fills missing values [cite: 301]
    ('scaler', RobustScaler()) # Handles outliers [cite: 302]
])

cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')), # Fills missing text [cite: 306]
    ('ohe', OneHotEncoder(handle_unknown='ignore')) # Turns text to 0/1 [cite: 307]
])

# 4. Combine into a ColumnTransformer
preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])

# 5. Save the preprocessor for later use
joblib.dump(preprocessor, 'models/preprocessor.pkl')
print("Preprocessing pipeline created and saved in 'models/' folder!")