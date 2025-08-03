import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model

# Generate synthetic credit card transaction data
def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    data = {
        'amount': np.random.normal(100, 50, num_samples),
        'transaction_time': np.random.randint(0, 24, num_samples),
        'location_x': np.random.rand(num_samples),
        'location_y': np.random.rand(num_samples),
        'merchant_id': np.random.randint(1000, 2000, num_samples),
        'is_fraud': np.random.choice([0, 1], num_samples, p=[0.95, 0.05]) # 5% fraud rate
    }
    return pd.DataFrame(data)

# Create the dataset
df = generate_synthetic_data()

# Feature Engineering (Transaction Embedding - simplified)
def create_transaction_embedding(df):
    df['transaction_embedding'] = df['amount'] + df['transaction_time'] * 0.1 + df['location_x'] * 5 + df['location_y'] * 5
    return df

df = create_transaction_embedding(df)

# Data Preprocessing
X = df[['amount', 'transaction_time', 'location_x', 'location_y', 'transaction_embedding']]
y = df['is_fraud']

# Scale the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the Autoencoder model
input_dim = X_train.shape[1]
encoding_dim = 3 # Reduced dimension for embedding

input_layer = Input(shape=(input_dim,))
encoder = Dense(encoding_dim, activation="relu")(input_layer)
decoder = Dense(input_dim, activation='sigmoid')(encoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)

# Compile the Autoencoder
autoencoder.compile(optimizer='adam', loss='mse')

# Train the Autoencoder
autoencoder.fit(X_train, X_train, epochs=10, batch_size=32, shuffle=True, validation_data=(X_test, X_test))

# Anomaly Detection using Reconstruction Error
predictions = autoencoder.predict(X_test)
mse = np.mean(np.power(X_test - predictions, 2), axis=1)

# Set a threshold for anomaly detection (adjust as needed)
threshold = np.percentile(mse, 95) # Top 5% reconstruction error

# Identify anomalies
anomalies = mse > threshold

# Evaluate the model
y_pred = np.zeros(len(y_test))
y_pred[anomalies] = 1

# Print evaluation metrics
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))