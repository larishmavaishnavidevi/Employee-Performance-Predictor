import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load Data
df = pd.read_csv('employee_features.csv')
X = df.drop(columns=['perf_band_next', 'employee_id'])
y = df['perf_band_next']

# 2. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=13, stratify=y
)

# 3. Load the Preprocessor we built earlier
preprocessor = joblib.load('models/preprocessor.pkl')

# 4. Transform the data into numbers
X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

# 5. Initialize and Train the Random Forest
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=13)
model.fit(X_train_transformed, y_train)

# 6. Evaluate the Model
y_pred = model.predict(X_test_transformed)
print("--- Model Evaluation Report ---")
print(classification_report(y_test, y_pred))

# 7. Save the final Model and the Fitted Preprocessor
joblib.dump(model, 'models/performance_model.pkl')
joblib.dump(preprocessor, 'models/preprocessor.pkl') 
print("Trained model and fitted preprocessor saved to 'models/' folder!")