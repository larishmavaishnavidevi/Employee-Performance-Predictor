import pandas as pd
import joblib

# 1. Load the Model and Preprocessor
model = joblib.load('models/performance_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')

# 2. Define a "New Employee" (Simulated Input)
# We use features similar to our training data schema
new_employee = pd.DataFrame({
    'age': [30],
    'experience_years': [5],
    'department': ['IT'],
    'salary': [85000],
    'training_hours': [45],
    'on_time_delivery_rate': [0.92],
    'prev_performance_score': [4]
})

# 3. Apply Preprocessing and Predict
# The preprocessor turns 'IT' into numbers so the model can read it
new_data_transformed = preprocessor.transform(new_employee)
prediction = model.predict(new_data_transformed)

print("--- HR SIMULATION RESULT ---")
print(f"Employee Dept: {new_employee['department'][0]} | Delivery Rate: {new_employee['on_time_delivery_rate'][0]*100}%")
print(f"AI PREDICTED PERFORMANCE BAND: {prediction[0]}")