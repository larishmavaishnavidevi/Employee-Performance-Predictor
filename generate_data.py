import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
num_employees = 1000

data = {
    'employee_id': range(1, num_employees + 1),
    'age': np.random.randint(22, 60, size=num_employees),
    'experience_years': np.random.randint(1, 40, size=num_employees),
    'department': np.random.choice(['IT', 'HR', 'Sales', 'Finance', 'Marketing'], size=num_employees),
    'salary': np.random.randint(30000, 150000, size=num_employees),
    'training_hours': np.random.randint(10, 100, size=num_employees),
    'on_time_delivery_rate': np.random.uniform(0.5, 1.0, size=num_employees),
    'prev_performance_score': np.random.randint(1, 6, size=num_employees),
    # Target: High (2), Medium (1), Low (0)
    'perf_band_next': np.random.choice(['High', 'Medium', 'Low'], size=num_employees, p=[0.2, 0.5, 0.3])
}

df = pd.DataFrame(data)
df.to_csv('employee_features.csv', index=False)
print("Project Started! 'employee_features.csv' has been created.")