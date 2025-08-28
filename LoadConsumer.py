import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


url = "https://corgis-edu.github.io/corgis/csv/electricity/electricity.csv"
data = pd.read_csv(url)


print("Dataset Shape:", data.shape)
print("Columns:", data.columns)
data.head()


features = ["Year", "Month", "Residential", "Commercial", "Industrial"]
X = data[features]
y = data["Total"]  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


edge_model = LinearRegression()
edge_model.fit(X_train, y_train)
y_pred_edge = edge_model.predict(X_test)


cloud_model = RandomForestRegressor(n_estimators=100, random_state=42)
cloud_model.fit(X_train, y_train)
y_pred_cloud = cloud_model.predict(X_test)


print("Edge Model (Linear Regression):")
print(" R2 Score:", r2_score(y_test, y_pred_edge))
print(" RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_edge)))

print("\nCloud Model (Random Forest):")
print(" R2 Score:", r2_score(y_test, y_pred_cloud))
print(" RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_cloud)))


plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred_edge, alpha=0.5, label="Edge (LR)", color="skyblue")
plt.scatter(y_test, y_pred_cloud, alpha=0.5, label="Cloud (RF)", color="orange")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
plt.xlabel("Actual kWh Consumption")
plt.ylabel("Predicted kWh Consumption")
plt.legend()
plt.title("Prediction Accuracy Comparison")
plt.show()


print("\nSimulating IoT Sensor Packets...")
for i in range(5):
    sample = X_test.sample(1)
    true_val = y_test.loc[sample.index].values[0]
    pred_edge = edge_model.predict(sample)[0]
    pred_cloud = cloud_model.predict(sample)[0]
    jitter = np.random.uniform(0.01, 0.1)  
    packet_loss = np.random.choice([0,1], p=[0.9,0.1])  

    print(f"Packet {i+1}: True={true_val:.2f}, Edge={pred_edge:.2f}, Cloud={pred_cloud:.2f}, Jitter={jitter:.3f}ms, Loss={packet_loss}")
    time.sleep(1)


plt.figure(figsize=(8,5))
sns.barplot(data=data.melt(id_vars=["Year","Month"], value_vars=["Residential","Commercial","Industrial"]),
            x="variable", y="value", estimator=np.mean, ci=None, palette="Set2")
plt.title("Average Power Load by Appliance Category")
plt.ylabel("kWh")
plt.show()


plt.figure(figsize=(8,6))
sns.heatmap(data[features+["Total"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()


fig, axs = plt.subplots(1,3, figsize=(18,5))


sns.lineplot(data=data, x="Daily", y="Total", ax=axs[0], color="blue")
axs[0].set_title("Live Total Energy Consumption")


latencies = np.random.normal(0.38, 0.05, 100)
axs[1].hist(latencies, bins=20, color="purple", alpha=0.7)
axs[1].set_title("Prediction Latency Distribution (ms)")


control_actions = {"Peak-Shaving":30, "Load Scheduling":45, "Normal Operation":25}
axs[2].pie(control_actions.values(), labels=control_actions.keys(), autopct='%1.1f%%', colors=["orange","skyblue","lightgreen"])
axs[2].set_title("Control Policy Distribution")

plt.show()
