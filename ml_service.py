# ml_service.py - Main ML service with Flask API
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class MLModelManager:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.model_metadata = {}
        
    def train_classification_model(self, data, target_column, model_type='random_forest'):
        """Train a classification model"""
        try:
            # Prepare data
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Handle categorical features
            categorical_columns = X.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                X[col] = self.encoders[col].fit_transform(X[col].astype(str))
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42
            )
            
            # Train model
            if model_type == 'random_forest':
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            elif model_type == 'logistic_regression':
                model = LogisticRegression(random_state=42)
            else:
                raise ValueError("Unsupported model type")
            
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Store model and preprocessing objects
            model_name = f"{model_type}_classifier"
            self.models[model_name] = model
            self.scalers[model_name] = scaler
            self.model_metadata[model_name] = {
                'type': 'classification',
                'features': list(X.columns),
                'target': target_column,
                'accuracy': accuracy,
                'model_type': model_type
            }
            
            return {
                'success': True,
                'model_name': model_name,
                'accuracy': accuracy,
                'message': f'Classification model trained successfully'
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def train_regression_model(self, data, target_column, model_type='random_forest'):
        """Train a regression model"""
        try:
            # Prepare data
            X = data.drop(columns=[target_column])
            y = data[target_column]
            
            # Handle categorical features
            categorical_columns = X.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                X[col] = self.encoders[col].fit_transform(X[col].astype(str))
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42
            )
            
            # Train model
            if model_type == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif model_type == 'linear_regression':
                model = LinearRegression()
            else:
                raise ValueError("Unsupported model type")
            
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            
            # Store model and preprocessing objects
            model_name = f"{model_type}_regressor"
            self.models[model_name] = model
            self.scalers[model_name] = scaler
            self.model_metadata[model_name] = {
                'type': 'regression',
                'features': list(X.columns),
                'target': target_column,
                'rmse': rmse,
                'mse': mse,
                'model_type': model_type
            }
            
            return {
                'success': True,
                'model_name': model_name,
                'rmse': rmse,
                'mse': mse,
                'message': f'Regression model trained successfully'
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def predict(self, model_name, input_data):
        """Make predictions using trained model"""
        try:
            if model_name not in self.models:
                return {'success': False, 'error': 'Model not found'}
            
            model = self.models[model_name]
            scaler = self.scalers[model_name]
            metadata = self.model_metadata[model_name]
            
            # Prepare input data
            if isinstance(input_data, dict):
                input_df = pd.DataFrame([input_data])
            else:
                input_df = pd.DataFrame(input_data)
            
            # Handle categorical features
            for col in input_df.select_dtypes(include=['object']).columns:
                if col in self.encoders:
                    input_df[col] = self.encoders[col].transform(input_df[col].astype(str))
            
            # Ensure all required features are present
            for feature in metadata['features']:
                if feature not in input_df.columns:
                    input_df[feature] = 0  # Default value
            
            # Reorder columns to match training data
            input_df = input_df[metadata['features']]
            
            # Scale input data
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            predictions = model.predict(input_scaled)
            
            # Get prediction probabilities for classification
            probabilities = None
            if metadata['type'] == 'classification' and hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(input_scaled)
            
            return {
                'success': True,
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist() if probabilities is not None else None,
                'model_type': metadata['type']
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def save_model(self, model_name, filepath):
        """Save model to file"""
        try:
            if model_name not in self.models:
                return {'success': False, 'error': 'Model not found'}
            
            model_data = {
                'model': self.models[model_name],
                'scaler': self.scalers[model_name],
                'encoders': self.encoders,
                'metadata': self.model_metadata[model_name]
            }
            
            joblib.dump(model_data, filepath)
            return {'success': True, 'message': f'Model saved to {filepath}'}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def load_model(self, filepath, model_name):
        """Load model from file"""
        try:
            model_data = joblib.load(filepath)
            
            self.models[model_name] = model_data['model']
            self.scalers[model_name] = model_data['scaler']
            self.encoders.update(model_data['encoders'])
            self.model_metadata[model_name] = model_data['metadata']
            
            return {'success': True, 'message': f'Model loaded from {filepath}'}
            
        except Exception as e:
            return {'success': False, 'error': str(e)}

# Initialize ML model manager
ml_manager = MLModelManager()

# Create sample data for demonstration
def create_sample_data():
    """Create sample datasets for testing"""
    np.random.seed(42)
    
    # Classification dataset (Customer Churn Prediction)
    n_samples = 1000
    classification_data = pd.DataFrame({
        'age': np.random.normal(35, 10, n_samples),
        'tenure': np.random.exponential(2, n_samples),
        'monthly_charges': np.random.normal(70, 20, n_samples),
        'total_charges': np.random.normal(2000, 1000, n_samples),
        'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
        'churn': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    })
    
    # Regression dataset (House Price Prediction)
    regression_data = pd.DataFrame({
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'sqft_living': np.random.normal(2000, 500, n_samples),
        'sqft_lot': np.random.normal(7500, 2000, n_samples),
        'floors': np.random.choice([1, 1.5, 2, 2.5, 3], n_samples),
        'condition': np.random.randint(1, 6, n_samples),
        'grade': np.random.randint(3, 13, n_samples),
        'price': np.random.normal(400000, 150000, n_samples)
    })
    
    return classification_data, regression_data

# API Routes

@app.route('/api/ml/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'OK', 'message': 'ML service is running'})

@app.route('/api/ml/models', methods=['GET'])
def get_models():
    """Get list of trained models"""
    models_info = {}
    for name, metadata in ml_manager.model_metadata.items():
        models_info[name] = metadata
    
    return jsonify({'models': models_info})

@app.route('/api/ml/train', methods=['POST'])
def train_model():
    """Train a new ML model"""
    try:
        data = request.json
        
        # For demo purposes, we'll use sample data
        # In real implementation, you'd receive data from the request
        classification_data, regression_data = create_sample_data()
        
        model_type = data.get('model_type', 'random_forest')
        problem_type = data.get('problem_type', 'classification')
        target_column = data.get('target_column')
        
        if problem_type == 'classification':
            if not target_column:
                target_column = 'churn'
            result = ml_manager.train_classification_model(
                classification_data, target_column, model_type
            )
        elif problem_type == 'regression':
            if not target_column:
                target_column = 'price'
            result = ml_manager.train_regression_model(
                regression_data, target_column, model_type
            )
        else:
            return jsonify({'success': False, 'error': 'Invalid problem type'}), 400
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ml/predict', methods=['POST'])
def make_prediction():
    """Make predictions using trained model"""
    try:
        data = request.json
        model_name = data.get('model_name')
        input_data = data.get('input_data')
        
        if not model_name or not input_data:
            return jsonify({
                'success': False, 
                'error': 'model_name and input_data are required'
            }), 400
        
        result = ml_manager.predict(model_name, input_data)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ml/predict/batch', methods=['POST'])
def batch_prediction():
    """Make batch predictions"""
    try:
        data = request.json
        model_name = data.get('model_name')
        input_data = data.get('input_data')  # Should be a list of dictionaries
        
        if not model_name or not input_data:
            return jsonify({
                'success': False, 
                'error': 'model_name and input_data are required'
            }), 400
        
        result = ml_manager.predict(model_name, input_data)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ml/save-model', methods=['POST'])
def save_model():
    """Save trained model to file"""
    try:
        data = request.json
        model_name = data.get('model_name')
        filepath = data.get('filepath', f'models/{model_name}.pkl')
        
        if not model_name:
            return jsonify({
                'success': False, 
                'error': 'model_name is required'
            }), 400
        
        result = ml_manager.save_model(model_name, filepath)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/ml/load-model', methods=['POST'])
def load_model():
    """Load model from file"""
    try:
        data = request.json
        filepath = data.get('filepath')
        model_name = data.get('model_name')
        
        if not filepath or not model_name:
            return jsonify({
                'success': False, 
                'error': 'filepath and model_name are required'
            }), 400
        
        result = ml_manager.load_model(filepath, model_name)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# Initialize with sample models on startup
def initialize_sample_models():
    """Initialize with sample trained models"""
    classification_data, regression_data = create_sample_data()
    
    # Train sample classification model
    ml_manager.train_classification_model(
        classification_data, 'churn', 'random_forest'
    )
    
    # Train sample regression model
    ml_manager.train_regression_model(
        regression_data, 'price', 'random_forest'
    )

if __name__ == '__main__':
    import os
    
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Initialize sample models before starting the app
    print("Initializing sample models...")
    initialize_sample_models()
    print("Sample models initialized successfully!")
    
    app.run(debug=True, port=5000, host='0.0.0.0')

# ============================================================================
# BACKEND INTEGRATION CODE (Add this to your existing Node.js backend)
# ============================================================================

"""
// Add this to your existing Node.js backend (server.js)

const axios = require('axios');

// Configuration for ML service
const ML_SERVICE_URL = process.env.ML_SERVICE_URL || 'http://localhost:5000';

// ML service helper functions
const mlService = {
  // Train a new model
  async trainModel(modelConfig) {
    try {
      const response = await axios.post(`${ML_SERVICE_URL}/api/ml/train`, modelConfig);
      return response.data;
    } catch (error) {
      console.error('ML service error:', error.response?.data || error.message);
      throw new Error('Failed to train model');
    }
  },

  // Make prediction
  async predict(modelName, inputData) {
    try {
      const response = await axios.post(`${ML_SERVICE_URL}/api/ml/predict`, {
        model_name: modelName,
        input_data: inputData
      });
      return response.data;
    } catch (error) {
      console.error('ML prediction error:', error.response?.data || error.message);
      throw new Error('Failed to make prediction');
    }
  },

  // Batch prediction
  async batchPredict(modelName, inputDataArray) {
    try {
      const response = await axios.post(`${ML_SERVICE_URL}/api/ml/predict/batch`, {
        model_name: modelName,
        input_data: inputDataArray
      });
      return response.data;
    } catch (error) {
      console.error('ML batch prediction error:', error.response?.data || error.message);
      throw new Error('Failed to make batch predictions');
    }
  },

  // Get available models
  async getModels() {
    try {
      const response = await axios.get(`${ML_SERVICE_URL}/api/ml/models`);
      return response.data;
    } catch (error) {
      console.error('ML service error:', error.response?.data || error.message);
      throw new Error('Failed to get models');
    }
  }
};

// API routes for ML integration

// Train model endpoint
app.post('/api/ml/train', authenticateToken, async (req, res) => {
  try {
    const { model_type, problem_type, target_column } = req.body;

    const modelConfig = {
      model_type: model_type || 'random_forest',
      problem_type: problem_type || 'classification',
      target_column
    };

    const result = await mlService.trainModel(modelConfig);

    // Log the training activity
    console.log(`User ${req.user.username} trained model:`, result.model_name);

    res.json(result);
  } catch (error) {
    console.error('Train model error:', error);
    res.status(500).json({ error: 'Failed to train model' });
  }
});

// Prediction endpoint
app.post('/api/ml/predict', authenticateToken, async (req, res) => {
  try {
    const { model_name, input_data } = req.body;

    if (!model_name || !input_data) {
      return res.status(400).json({ error: 'model_name and input_data are required' });
    }

    const result = await mlService.predict(model_name, input_data);

    // Log the prediction activity
    console.log(`User ${req.user.username} made prediction with model:`, model_name);

    res.json(result);
  } catch (error) {
    console.error('Prediction error:', error);
    res.status(500).json({ error: 'Failed to make prediction' });
  }
});

// Batch prediction endpoint
app.post('/api/ml/predict/batch', authenticateToken, async (req, res) => {
  try {
    const { model_name, input_data } = req.body;

    if (!model_name || !input_data || !Array.isArray(input_data)) {
      return res.status(400).json({ 
        error: 'model_name and input_data (array) are required' 
      });
    }

    const result = await mlService.batchPredict(model_name, input_data);

    // Log the batch prediction activity
    console.log(`User ${req.user.username} made batch prediction with model:`, model_name);

    res.json(result);
  } catch (error) {
    console.error('Batch prediction error:', error);
    res.status(500).json({ error: 'Failed to make batch predictions' });
  }
});

// Get available models
app.get('/api/ml/models', authenticateToken, async (req, res) => {
  try {
    const result = await mlService.getModels();
    res.json(result);
  } catch (error) {
    console.error('Get models error:', error);
    res.status(500).json({ error: 'Failed to get models' });
  }
});

// Admin only - Advanced ML operations
app.post('/api/admin/ml/retrain', authenticateToken, requireAdmin, async (req, res) => {
  try {
    // Custom retraining logic for admin users
    const { model_name, new_data } = req.body;
    
    // Implementation depends on your specific needs
    res.json({ message: 'Model retrained successfully' });
  } catch (error) {
    console.error('Admin retrain error:', error);
    res.status(500).json({ error: 'Failed to retrain model' });
  }
});

// Don't forget to install axios in your Node.js project:
// npm install axios
"""