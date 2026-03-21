"""
Test script for the Autism Prediction System
"""
from predictive_system import AutismPredictionSystem

def test_predictive_system():
    """Test the predictive system with an example"""
    
    print("="*70)
    print("Testing Autism Spectrum Disorder Prediction System")
    print("="*70)
    
    # Initialize the system
    try:
        predictor = AutismPredictionSystem()
        print("\n[OK] Predictive system initialized successfully\n")
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize: {e}\n")
        return
    
    # Show feature requirements
    print("Feature Requirements:")
    print("-"*70)
    requirements = predictor.get_feature_requirements()
    for feature, req in list(requirements.items())[:5]:
        print(f"{feature}: {req}")
    print("... (and more features)")
    
    # Test with example input
    print("\n" + "="*70)
    print("Example Prediction Test")
    print("="*70)
    
    example_input = {
        'A1_Score': 1,
        'A2_Score': 1,
        'A3_Score': 1,
        'A4_Score': 0,
        'A5_Score': 1,
        'A6_Score': 0,
        'A7_Score': 1,
        'A8_Score': 1,
        'A9_Score': 1,
        'A10_Score': 1,
        'age': 7.0,
        'gender': 'm',
        'ethnicity': 'Asian',
        'jaundice': 'yes',
        'austim': 'yes',
        'contry_of_res': 'United States',
        'used_app_before': 'no',
        'result': 14.851484,
        'relation': 'Others'
    }
    
    print("\nInput Data:")
    print("-"*70)
    for key, value in example_input.items():
        print(f"  {key}: {value}")
    
    result = predictor.predict(example_input)
    
    print("\nPrediction Result:")
    print("-"*70)
    if result['success']:
        print(f"[OK] Prediction: {result['prediction_label']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Probability (No ASD): {result['probability_no_asd']:.4f}")
        print(f"  Probability (ASD): {result['probability_asd']:.4f}")
    else:
        print(f"[ERROR] Error: {result['error']}")
    print("\n" + "="*70)
    print("Negative Case Test")
    print("="*70)
    
    negative_input = {
        'A1_Score': 0,
        'A2_Score': 0,
        'A3_Score': 0,
        'A4_Score': 0,
        'A5_Score': 0,
        'A6_Score': 0,
        'A7_Score': 0,
        'A8_Score': 0,
        'A9_Score': 0,
        'A10_Score': 0,
        'age': 35.0,
        'gender': 'f',
        'ethnicity': 'White-European',
        'jaundice': 'no',
        'austim': 'no',
        'contry_of_res': 'United Kingdom',
        'used_app_before': 'no',
        'result': 2.5,
        'relation': 'Self'
    }
    
    result = predictor.predict(negative_input)
    
    print("\nPrediction Result:")
    print("-"*70)
    if result['success']:
        print(f"[OK] Prediction: {result['prediction_label']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Probability (No ASD): {result['probability_no_asd']:.4f}")
        print(f"  Probability (ASD): {result['probability_asd']:.4f}")
    else:
        print(f"[ERROR] Error: {result['error']}")
    
    print("\n" + "="*70)
    print("Testing Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_predictive_system()
