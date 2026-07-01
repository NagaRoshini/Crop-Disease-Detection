# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

def create_sample_data():
    """
    Creates a small sample dataset with Temperature, Humidity, Rainfall, Crop, and Disease columns.
    """
    data = {
        'Temperature': [28, 30, 22, 23, 25, 27, 33, 35, 21, 24, 32, 26, 29, 31, 34],
        'Humidity': [80, 85, 70, 72, 75, 78, 88, 90, 65, 68, 87, 76, 82, 84, 89],
        'Rainfall': [100, 120, 90, 92, 110, 95, 130, 140, 85, 88, 135, 102, 115, 125, 138],
        'Crop': [
            'Rice', 'Rice', 'Wheat', 'Wheat', 'Maize',
            'Maize', 'Sugarcane', 'Sugarcane', 'Cotton', 'Cotton',
            'Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane'
        ],
        'Disease': [
            'Leaf Blight', 'Bacterial Leaf Streak', 'Rust', 'Smuts', 'Leaf Spot',
            'Downy Mildew', 'Red Rot', 'Wilt', 'Bollworm', 'Leaf Curl',
            'Leaf Blast', 'Rust', 'Leaf Spot', 'Bollworm', 'Wilt'
        ]
    }

    df = pd.DataFrame(data)
    return df

def train_and_save():
    print("📊 Creating sample dataset...")
    df = create_sample_data()
    print(df.head())

    # Features and target
    X = df[['Temperature', 'Humidity', 'Rainfall']]
    y = df['Disease']

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42
    )

    # Train Random Forest model
    print("🌲 Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save trained model and label encoder
    with open("crop_disease_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    print("🎉 Model trained successfully!")
    print("✅ Files saved: crop_disease_model.pkl and label_encoder.pkl")

if __name__ == "__main__":
    train_and_save()
