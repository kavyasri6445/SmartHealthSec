import pandas as pd
import numpy as np

# Create dummy IoT data
np.random.seed(42)
data = {
    'packet_size': np.random.randint(20, 1500, 1000),
    'duration': np.random.uniform(0.1, 10.0, 1000),
    'src_bytes': np.random.randint(0, 20000, 1000),
    'dst_bytes': np.random.randint(0, 20000, 1000),
    'protocol': np.random.choice([0, 1], 1000),  # 0=TCP, 1=UDP
    'label': np.random.choice([0, 1], 1000, p=[0.7, 0.3])  # 0=Normal, 1=Attack
}
df = pd.DataFrame(data)
df.to_csv("iot_data.csv", index=False)
print("✅ Dataset created: iot_data.csv")
