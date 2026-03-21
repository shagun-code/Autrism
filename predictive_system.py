import pickle
import pandas as pd
import numpy as np

class AutismPredictionSystem:
    """
    Predictive system for Autism Spectrum Disorder (ASD) prediction
    using trained Random Forest model and label encoders
    """
    
    def __init__(self, model_path='best_model.pkl', encoders_path='encoders.pkl'):
        """
        Initialize the prediction system by loading the model and encoders
        
        Parameters:
        -----------
        model_path : str
            Path to the saved model pickle file
        encoders_path : str
            Path to the saved encoders pickle file
        """
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"[OK] Model loaded successfully from {model_path}")
        except FileNotFoundError:
            print(f"Error: Model file not found at {model_path}")
            raise
        
        try:
            with open(encoders_path, 'rb') as f:
                self.encoders = pickle.load(f)
            print(f"[OK] Encoders loaded successfully from {encoders_path}")
        except FileNotFoundError:
            print(f"Error: Encoders file not found at {encoders_path}")
            raise
        
        # Define feature names in correct order
        self.feature_names = [
            'A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score',
            'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score',
            'age', 'gender', 'ethnicity', 'jaundice', 'austim',
            'contry_of_res', 'used_app_before', 'result', 'relation'
        ]
        
        self.categorical_features = [
            'gender', 'ethnicity', 'jaundice', 'austim',
            'contry_of_res', 'used_app_before', 'relation'
        ]
        
        self.numerical_features = [
            'A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score',
            'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score',
            'age', 'result'
        ]
    
    def validate_input(self, input_dict):
        """
        Validate input data before making predictions
        
        Parameters:
        -----------
        input_dict : dict
            Dictionary containing the input features
        
        Returns:
        --------
        bool, str
            Tuple of (is_valid, error_message)
        """
        # Check if all required features are present
        for feature in self.feature_names:
            if feature not in input_dict:
                return False, f"Missing feature: {feature}"
        
        # Validate AQ-10 scores (should be 0 or 1)
        for i in range(1, 11):
            score_name = f'A{i}_Score'
            if input_dict[score_name] not in [0, 1]:
                return False, f"{score_name} must be 0 or 1"
        
        # Validate age (should be between 0 and 100)
        if not (0 <= input_dict['age'] <= 100):
            return False, "Age must be between 0 and 100"
        
        # Validate result (AQ-10 test score)
        if not isinstance(input_dict['result'], (int, float)):
            return False, "Result must be a number"
        
        # Validate categorical features
        for cat_feature in self.categorical_features:
            if cat_feature in self.encoders:
                valid_classes = list(self.encoders[cat_feature].classes_)
                if input_dict[cat_feature] not in valid_classes:
                    return False, f"{cat_feature} must be one of {valid_classes}"
        
        return True, "All inputs are valid"
    
    def prepare_input(self, input_dict):
        """
        Prepare and encode input data for the model
        
        Parameters:
        -----------
        input_dict : dict
            Dictionary containing the input features
        
        Returns:
        --------
        pd.DataFrame
            Encoded dataframe ready for prediction
        """
        # Create a copy to avoid modifying the original
        input_dict = input_dict.copy()
        
        # Encode categorical features
        for cat_feature in self.categorical_features:
            if cat_feature in input_dict and cat_feature in self.encoders:
                input_dict[cat_feature] = self.encoders[cat_feature].transform(
                    [input_dict[cat_feature]]
                )[0]
        
        # Create DataFrame with features in the correct order
        input_df = pd.DataFrame([{feature: input_dict[feature] 
                                  for feature in self.feature_names}])
        
        return input_df
    
    def predict(self, input_dict):
        """
        Make a prediction based on input features
        
        Parameters:
        -----------
        input_dict : dict
            Dictionary containing all required features
        
        Returns:
        --------
        dict
            Dictionary containing prediction results
        """
        # Validate input
        is_valid, message = self.validate_input(input_dict)
        if not is_valid:
            return {
                'success': False,
                'error': message,
                'prediction': None,
                'probability': None,
                'confidence': None
            }
        
        # Prepare input
        input_df = self.prepare_input(input_dict)
        
        # Make prediction
        try:
            prediction = self.model.predict(input_df)[0]
            probabilities = self.model.predict_proba(input_df)[0]
            confidence = max(probabilities)
            
            return {
                'success': True,
                'prediction': int(prediction),
                'prediction_label': 'Positive for ASD' if prediction == 1 else 'Negative for ASD',
                'probability_no_asd': float(probabilities[0]),
                'probability_asd': float(probabilities[1]),
                'confidence': float(confidence),
                'error': None
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'prediction': None,
                'probability': None,
                'confidence': None
            }
    
    def get_feature_requirements(self):
        """
        Get information about required features and their valid values
        
        Returns:
        --------
        dict
            Dictionary containing feature requirements
        """
        requirements = {}
        
        # Numerical features requirements
        for feature in self.numerical_features:
            if feature.startswith('A'):
                requirements[feature] = {
                    'type': 'integer',
                    'valid_values': [0, 1],
                    'description': 'AQ-10 Test Score'
                }
            elif feature == 'age':
                requirements[feature] = {
                    'type': 'float',
                    'range': [0, 100],
                    'description': 'Age in years'
                }
            elif feature == 'result':
                requirements[feature] = {
                    'type': 'float',
                    'description': 'AQ-10 Screening Test Result'
                }
        
        # Categorical features requirements
        for cat_feature in self.categorical_features:
            if cat_feature in self.encoders:
                requirements[cat_feature] = {
                    'type': 'categorical',
                    'valid_values': list(self.encoders[cat_feature].classes_),
                    'description': f'Valid values for {cat_feature}'
                }
        
        return requirements


def main():
    """
    Example usage of the AutismPredictionSystem
    """
    print("="*60)
    print("Autism Spectrum Disorder Prediction System")
    print("="*60)
    
    # Initialize the system
    try:
        predictor = AutismPredictionSystem()
    except Exception as e:
        print(f"Failed to initialize prediction system: {e}")
        return
    
    # Example: Interactive prediction
    print("\nAvailable commands:")
    print("  'predict' - Make a prediction")
    print("  'features' - Show feature requirements")
    print("  'example' - Run example prediction")
    print("  'quit' - Exit the program")
    print()
    
    while True:
        command = input("Enter command: ").strip().lower()
        
        if command == 'quit':
            print("Exiting...")
            break
        
        elif command == 'features':
            requirements = predictor.get_feature_requirements()
            print("\nFeature Requirements:")
            print("-"*60)
            for feature, req in requirements.items():
                print(f"\n{feature}:")
                for key, value in req.items():
                    print(f"  {key}: {value}")
        
        elif command == 'example':
            # Example prediction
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
                'gender': 'Male',
                'ethnicity': 'Asian',
                'jaundice': 'No',
                'austim': 'Yes',
                'contry_of_res': 'United States',
                'used_app_before': 'No',
                'result': 14.851484,
                'relation': 'Others'
            }
            
            print("\nExample Input:")
            for key, value in example_input.items():
                print(f"  {key}: {value}")
            
            result = predictor.predict(example_input)
            
            print("\nPrediction Result:")
            print("-"*60)
            if result['success']:
                print(f"Prediction: {result['prediction_label']}")
                print(f"Confidence: {result['confidence']:.2%}")
                print(f"Probability No ASD: {result['probability_no_asd']:.4f}")
                print(f"Probability ASD: {result['probability_asd']:.4f}")
            else:
                print(f"Error: {result['error']}")
        
        elif command == 'predict':
            print("\nEnter feature values:")
            try:
                input_dict = {}
                
                # Collect numerical features
                for i in range(1, 11):
                    score_name = f'A{i}_Score'
                    score = int(input(f"{score_name} (0 or 1): "))
                    input_dict[score_name] = score
                
                input_dict['age'] = float(input("Age (0-100): "))
                input_dict['result'] = float(input("AQ-10 Test Result: "))
                
                # Collect categorical features
                requirements = predictor.get_feature_requirements()
                for cat_feature in predictor.categorical_features:
                    if cat_feature in requirements:
                        valid_values = requirements[cat_feature]['valid_values']
                        print(f"\n{cat_feature} options: {valid_values}")
                        value = input(f"Enter {cat_feature}: ")
                        input_dict[cat_feature] = value
                
                # Make prediction
                result = predictor.predict(input_dict)
                
                print("\nPrediction Result:")
                print("-"*60)
                if result['success']:
                    print(f"Prediction: {result['prediction_label']}")
                    print(f"Confidence: {result['confidence']:.2%}")
                    print(f"Probability No ASD: {result['probability_no_asd']:.4f}")
                    print(f"Probability ASD: {result['probability_asd']:.4f}")
                else:
                    print(f"Error: {result['error']}")
            
            except ValueError as e:
                print(f"Invalid input: {e}")
        
        else:
            print("Invalid command. Try 'predict', 'features', 'example', or 'quit'")


if __name__ == "__main__":
    main()
