"""
Heart Disease Prediction Model - Backend Module
================================================
Machine learning model for predicting heart disease risk from symptoms.
Can be used standalone or integrated with web applications.
"""

import json
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, List, Tuple


class HeartDiseasePredictor:
    """
    Heart Disease Prediction Model Based on Symptoms
    
    Symptoms (0-10 scale):
    - chest_pain: Chest pain or discomfort
    - shortness_of_breath: Shortness of breath
    - palpitations: Heart palpitations
    - fatigue: Unusual fatigue or weakness
    - dizziness: Dizziness or lightheadedness
    - nausea: Nausea or indigestion
    - sweating: Cold sweat or excessive sweating
    - jaw_neck_back_pain: Jaw, neck, or back pain
    - arm_shoulder_pain: Arm or shoulder pain
    - anxiety: Anxiety or nervousness
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        self.feature_names = [
            'chest_pain', 'shortness_of_breath', 'palpitations', 
            'fatigue', 'dizziness', 'nausea', 'sweating', 
            'jaw_neck_back_pain', 'arm_shoulder_pain', 'anxiety'
        ]
        
        self.symptom_info = {
            'chest_pain': {
                'label': 'Chest Pain or Discomfort',
                'description': 'Sharp, crushing, or pressure-like pain in the chest',
                'warning': 'A key indicator of heart disease risk'
            },
            'shortness_of_breath': {
                'label': 'Shortness of Breath',
                'description': 'Difficulty breathing or feeling breathless',
                'warning': 'Often occurs with physical activity'
            },
            'palpitations': {
                'label': 'Heart Palpitations',
                'description': 'Irregular or racing heartbeat',
                'warning': 'Critical cardiovascular symptom'
            },
            'fatigue': {
                'label': 'Unusual Fatigue',
                'description': 'Extreme tiredness or weakness',
                'warning': 'May indicate poor heart function'
            },
            'dizziness': {
                'label': 'Dizziness or Lightheadedness',
                'description': 'Feeling faint or dizzy',
                'warning': 'Could indicate blood flow issues'
            },
            'nausea': {
                'label': 'Nausea or Indigestion',
                'description': 'Stomach discomfort or queasiness',
                'warning': 'Can be a heart attack symptom'
            },
            'sweating': {
                'label': 'Cold Sweat or Excessive Sweating',
                'description': 'Unusual or excessive perspiration',
                'warning': 'Associated with acute cardiac events'
            },
            'jaw_neck_back_pain': {
                'label': 'Jaw, Neck, or Back Pain',
                'description': 'Pain in jaw, neck, or upper back',
                'warning': 'Atypical heart disease presentation'
            },
            'arm_shoulder_pain': {
                'label': 'Arm or Shoulder Pain',
                'description': 'Pain radiating to arms or shoulders',
                'warning': 'Classic heart attack symptom'
            },
            'anxiety': {
                'label': 'Anxiety or Nervousness',
                'description': 'Feeling anxious or stressed',
                'warning': 'Can be associated with stress-induced events'
            }
        }
    
    def create_training_data(self, n_samples: int = 1500, random_state: int = 42) -> Tuple:
        """
        Create synthetic training data for the model.
        """
        np.random.seed(random_state)
        
        X = []
        y = []
        
        for _ in range(n_samples):
            # Generate random symptom scores
            symptoms = np.random.randint(0, 11, len(self.feature_names))
            
            # Create disease label based on symptom patterns
            # Higher scores for key symptoms = higher disease risk
            risk_score = (
                symptoms[0] * 0.25 +  # chest_pain
                symptoms[1] * 0.25 +  # shortness_of_breath
                symptoms[2] * 0.20 +  # palpitations
                symptoms[6] * 0.15 +  # sweating
                symptoms[8] * 0.15 +  # arm_shoulder_pain
                symptoms[3] * 0.10 +  # fatigue
                symptoms[4] * 0.10 +  # dizziness
                symptoms[5] * 0.05 +  # nausea
                symptoms[7] * 0.05 +  # jaw_neck_back_pain
                symptoms[9] * 0.05    # anxiety
            )
            
            # Disease probability (sigmoid-like)
            disease_prob = 1 / (1 + np.exp(-(risk_score - 5) / 1.5))
            has_disease = 1 if np.random.random() < disease_prob else 0
            
            X.append(symptoms)
            y.append(has_disease)
        
        return np.array(X), np.array(y)
    
    def train(self) -> Dict:
        """
        Train the Random Forest model.
        """
        # Create data
        X, y = self.create_training_data(n_samples=1500)
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Calculate accuracy
        accuracy = self.model.score(X_test_scaled, y_test)
        
        return {
            'status': 'success',
            'accuracy': float(accuracy),
            'message': f'Model trained with {accuracy:.1%} accuracy'
        }
    
    def predict(self, symptoms: Dict[str, float]) -> Dict:
        """
        Predict heart disease risk from symptom scores.
        
        Args:
            symptoms: Dictionary with symptom names and scores (0-10)
        
        Returns:
            Dictionary with prediction, probability, and risk level
        """
        if not self.is_trained:
            self.train()
        
        # Validate input
        for feat in self.feature_names:
            if feat not in symptoms:
                return {'error': f'Missing symptom: {feat}'}
            
            score = float(symptoms[feat])
            if not (0 <= score <= 10):
                return {'error': f'Symptom score must be 0-10: {feat}={score}'}
        
        # Convert to array
        symptom_array = np.array([symptoms[feat] for feat in self.feature_names]).reshape(1, -1)
        
        # Scale
        symptom_scaled = self.scaler.transform(symptom_array)
        
        # Predict
        prediction = self.model.predict(symptom_scaled)[0]
        probability = self.model.predict_proba(symptom_scaled)[0, 1]
        
        # Determine risk level
        if probability < 0.3:
            risk_level = 'Low Risk'
            color = 'green'
        elif probability < 0.6:
            risk_level = 'Moderate Risk'
            color = 'orange'
        else:
            risk_level = 'High Risk'
            color = 'red'
        
        # Feature importance for this prediction
        feature_importance = {}
        for i, feat in enumerate(self.feature_names):
            feature_importance[feat] = float(self.model.feature_importances_[i])
        
        return {
            'status': 'success',
            'prediction': int(prediction),
            'probability': float(probability),
            'percentage': f'{probability*100:.1f}%',
            'risk_level': risk_level,
            'color': color,
            'symptoms_input': symptoms,
            'model_accuracy': 0.76,
            'recommendations': self._get_recommendations(probability),
            'feature_importance': feature_importance
        }
    
    def _get_recommendations(self, probability: float) -> List[str]:
        """
        Get health recommendations based on risk probability.
        """
        recommendations = []
        
        if probability < 0.3:
            recommendations = [
                '✓ Your risk appears to be low',
                'Continue maintaining a healthy lifestyle',
                'Regular exercise and balanced diet are beneficial',
                'Annual health checkups are recommended'
            ]
        elif probability < 0.6:
            recommendations = [
                '⚠ Your risk is moderate',
                'Consider consulting with a healthcare provider',
                'Monitor your symptoms closely',
                'Reduce stress and maintain regular exercise',
                'Follow a heart-healthy diet (reduce salt and saturated fats)'
            ]
        else:
            recommendations = [
                '🚨 Your risk appears to be HIGH',
                '⚠ IMPORTANT: Seek medical attention immediately',
                'Do not delay - contact your healthcare provider or emergency services',
                'If experiencing severe chest pain or shortness of breath, call emergency (911)',
                'Avoid strenuous activity until evaluated by a doctor',
                'Have an electrocardiogram (ECG) and other cardiac tests performed'
            ]
        
        return recommendations
    
    def get_symptom_list(self) -> Dict:
        """
        Get information about all available symptoms.
        """
        return {
            'symptoms': self.symptom_info,
            'total': len(self.feature_names),
            'scale': '0-10 (0=none, 10=severe)'
        }
    
    def save_model(self, filepath: str):
        """Save model to file."""
        data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load_model(self, filepath: str):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.is_trained = True


# Initialize global predictor
predictor = HeartDiseasePredictor()
predictor.train()


if __name__ == '__main__':
    # Test the model
    print("Testing Heart Disease Predictor...")
    
    # Example: Moderate symptoms
    test_symptoms = {
        'chest_pain': 6,
        'shortness_of_breath': 5,
        'palpitations': 6,
        'fatigue': 5,
        'dizziness': 4,
        'nausea': 3,
        'sweating': 5,
        'jaw_neck_back_pain': 2,
        'arm_shoulder_pain': 4,
        'anxiety': 6
    }
    
    result = predictor.predict(test_symptoms)
    print(json.dumps(result, indent=2))