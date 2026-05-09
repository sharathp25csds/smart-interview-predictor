import joblib
import numpy as np

# Load saved model and scaler
model  = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

def predict_selection(candidate_data: dict) -> dict:
    features = np.array([[
        candidate_data['years_experience'],
        candidate_data['gpa'],
        candidate_data['num_skills'],
        candidate_data['num_projects'],
        candidate_data['communication_score'],
        candidate_data['technical_score'],
        candidate_data['has_internship'],
        candidate_data['certifications']
    ]])

    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]
    probability     = model.predict_proba(features_scaled)[0][1]

    return {
        'selected':    bool(prediction),
        'probability': round(float(probability) * 100, 2),
        'label':       'Selected ✅' if prediction == 1 else 'Rejected ❌'
    }

# Test
if __name__ == '__main__':
    sample = {
        'years_experience':    3,
        'gpa':                 3.7,
        'num_skills':          10,
        'num_projects':        5,
        'communication_score': 8,
        'technical_score':     9,
        'has_internship':      1,
        'certifications':      3
    }
    result = predict_selection(sample)
    print(result)