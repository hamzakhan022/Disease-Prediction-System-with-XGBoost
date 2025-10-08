import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import xgboost as xgb
import joblib
import logging
import os
import zipfile
from typing import Tuple, Dict, Any, Optional
import warnings
import kaggle
from scipy import stats
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DiseasePredictor:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.feature_names = None
        self.original_features = None
        self.is_fitted = False
        
    def download_kaggle_dataset(self, dataset_name: str, download_path: str = './data/') -> str:
        os.makedirs(download_path, exist_ok=True)
        
        try:
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(dataset_name, path=download_path, unzip=True)
            logger.info(f"Dataset {dataset_name} downloaded successfully to {download_path}")
            
            csv_files = [f for f in os.listdir(download_path) if f.endswith('.csv')]
            if csv_files:
                return os.path.join(download_path, csv_files[0])
            else:
                raise FileNotFoundError("No CSV files found in downloaded dataset")
                
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            raise
    
    def load_data(self, filepath: Optional[str] = None, dataset_name: str = 'johnsmith88/heart-disease-dataset') -> pd.DataFrame:
        if filepath is None:
            filepath = self.download_kaggle_dataset(dataset_name)
        
        try:
            df = pd.read_csv(filepath)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def detect_outliers_iqr(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        df_clean = df.copy()
        outlier_indices = set()
        
        for col in columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            col_outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)].index
            outlier_indices.update(col_outliers)
        
        logger.info(f"Detected {len(outlier_indices)} outlier rows")
        return df_clean.drop(outlier_indices)
    
    def handle_zero_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df_processed = df.copy()
        
        # Updated columns for heart disease dataset
        zero_replacement_cols = ['chol', 'trestbps', 'thalach', 'oldpeak', 'ca']
        
        for col in zero_replacement_cols:
            if col in df_processed.columns:
                median_val = df_processed[df_processed[col] != 0][col].median()
                df_processed[col] = df_processed[col].replace(0, median_val)
                logger.info(f"Replaced {col} zeros with median: {median_val:.2f}")
        
        return df_processed
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df_features = df.copy()
        
        # Heart disease specific features
        if 'age' in df_features.columns and 'thalach' in df_features.columns:
            df_features['Age_Thalach_Interaction'] = df_features['age'] * df_features['thalach']
            df_features['Age_Group'] = pd.cut(df_features['age'],
                                            bins=[0, 40, 55, float('inf')],
                                            labels=[0, 1, 2])
        
        if 'chol' in df_features.columns:
            df_features['Chol_Category'] = pd.cut(df_features['chol'],
                                                bins=[0, 200, 240, float('inf')],
                                                labels=[0, 1, 2])
        
        if 'trestbps' in df_features.columns:
            df_features['BP_Category'] = pd.cut(df_features['trestbps'],
                                              bins=[0, 120, 140, float('inf')],
                                              labels=[0, 1, 2])
        
        if 'thalach' in df_features.columns:
            df_features['Thalach_Category'] = pd.cut(df_features['thalach'],
                                                  bins=[0, 120, 150, float('inf')],
                                                  labels=[0, 1, 2])
        
        if 'chol' in df_features.columns and 'trestbps' in df_features.columns:
            df_features['Chol_BP_Ratio'] = df_features['chol'] / (df_features['trestbps'] + 1)
        
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col not in ['Outcome']:
                df_features[f'{col}_squared'] = df_features[col] ** 2
                df_features[f'{col}_log'] = np.log1p(df_features[col])
        
        logger.info(f"Feature engineering completed. New shape: {df_features.shape}")
        return df_features
    
    def select_features(self, X: np.ndarray, y: np.ndarray, method: str = 'rfe', k: int = 15) -> np.ndarray:
        if method == 'univariate':
            self.feature_selector = SelectKBest(f_classif, k=k)
        elif method == 'rfe':
            base_estimator = xgb.XGBClassifier(random_state=self.random_state, eval_metric='logloss')
            self.feature_selector = RFE(base_estimator, n_features_to_select=k)
        
        X_selected = self.feature_selector.fit_transform(X, y)
        selected_indices = self.feature_selector.get_support(indices=True)
        selected_features = [self.original_features[i] for i in selected_indices]
        
        logger.info(f"Selected {X_selected.shape[1]} features using {method}: {selected_features[:5]}...")
        return X_selected
    
    def preprocess_data(self, df: pd.DataFrame, target_col: str = 'target') -> Tuple[np.ndarray, np.ndarray]:
        df_clean = df.dropna()
        
        df_clean = self.handle_zero_values(df_clean)
        
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.drop(target_col).tolist()
        df_clean = self.detect_outliers_iqr(df_clean, numeric_cols)
        
        df_engineered = self.create_features(df_clean)
        
        X = df_engineered.drop(columns=[target_col])
        y = df_engineered[target_col]
        
        self.original_features = X.columns.tolist()
        
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y) if y.dtype == 'object' else y.values
        
        X_selected = self.select_features(X_scaled, y_encoded, method='rfe', k=min(15, X_scaled.shape[1]))
        
        selected_indices = self.feature_selector.get_support(indices=True)
        self.feature_names = [self.original_features[i] for i in selected_indices]
        
        logger.info(f"Preprocessing completed. Features: {X_selected.shape[1]}, Samples: {X_selected.shape[0]}")
        return X_selected, y_encoded
    
    def train(self, X: np.ndarray, y: np.ndarray, optimize_hyperparams: bool = True) -> Dict[str, float]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        if optimize_hyperparams:
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0.1, 1, 2]
            }
            
            xgb_model = xgb.XGBClassifier(
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            )
            
            grid_search = GridSearchCV(
                xgb_model, param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                reg_alpha=0.1,
                reg_lambda=1,
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            )
            self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='macro'),
            'cv_score': cross_val_score(self.model, X_train, y_train, cv=5, scoring='f1_macro').mean()
        }
        
        self.confusion_matrix = confusion_matrix(y_test, y_pred)
        self.is_fitted = True
        
        logger.info(f"Training completed. Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        X_selected = self.feature_selector.transform(X_scaled)
        predictions = self.model.predict(X_selected)
        
        if hasattr(self.label_encoder, 'classes_'):
            return self.label_encoder.inverse_transform(predictions)
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        X_selected = self.feature_selector.transform(X_scaled)
        return self.model.predict_proba(X_selected)
    
    def get_feature_importance(self) -> Dict[str, float]:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")
        
        importance_dict = dict(zip(self.feature_names, self.model.feature_importances_))
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    def save_model(self, filepath: str) -> None:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call train() first.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_selector': self.feature_selector,
            'feature_names': self.feature_names,
            'original_features': self.original_features
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved successfully to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_selector = model_data['feature_selector']
        self.feature_names = model_data['feature_names']
        self.original_features = model_data['original_features']
        self.is_fitted = True
        logger.info(f"Model loaded successfully from {filepath}")

def main():
    predictor = DiseasePredictor()
    
    # Load the Heart Disease dataset directly from the local file
    df = predictor.load_data(filepath='./data/heart.csv')
    
    # Print the first few rows and columns to verify the data
    print("Dataset columns:", df.columns.tolist())
    print("First few rows:")
    print(df.head())
    
    # Preprocess the data with the target column 'target'
    X, y = predictor.preprocess_data(df, 'target')
    
    metrics = predictor.train(X, y, optimize_hyperparams=True)
    
    print(f"Model Performance:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"CV Score: {metrics['cv_score']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(predictor.confusion_matrix)
    
    print(f"\nTop 10 Feature Importances:")
    feature_importance = predictor.get_feature_importance()
    for feature, importance in list(feature_importance.items())[:10]:
        print(f"{feature}: {importance:.4f}")
    
    predictor.save_model('heart_disease_predictor_model.pkl')

if __name__ == "__main__":
    main()