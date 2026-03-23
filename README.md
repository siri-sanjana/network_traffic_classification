# Network Traffic Classification

## About
A machine learning based network traffic classification system designed to detect VPN usage in encrypted traffic patterns using feature analysis across multiple time-window configurations.

## Project Structure
- `convert_data.py`: Pre-processing and conversion of raw network traffic data.
- `data_analysis.py`: Exploratory Data Analysis (EDA) to understand feature distributions and correlations.
- `run_pca.py`: Dimensionality reduction using Principal Component Analysis (PCA) to optimize model performance.
- `train_model.py`: Training and evaluation of multiple machine learning models (Random Forest, KNN, SVM, MLP).
- `visualize_data.py`: Data visualization for pattern recognition and feature analysis.
- `visualize_results.py`: Visualization of model performance metrics (Accuracy, F1-score).

## Methodology
The pipeline involves several key stages:
1. **Data Pre-processing**: Cleaning and scaling the dataset to prepare it for machine learning analysis.
2. **Exploratory Data Analysis**: Analyzing the dataset to identify key features and traffic patterns.
3. **Dimensionality Reduction**: Applying PCA to reduce the feature space while retaining 95% of the variance.
4. **Model Training**: Utilizing a diverse set of classifiers to determine the most effective approach for traffic detection.
5. **Performance Evaluation**: Evaluating models based on Accuracy and F1-score across different time-window datasets.

## Requirements
- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Usage
1. **Data Processing**: Run `convert_data.py` to prepare the datasets.
2. **EDA**: Use `data_analysis.py` to gain insights into the processed traffic.
3. **Model Training**: Execute `train_model.py` to train and evaluate the classifiers.
4. **Visualization**: Run the visualization scripts to generate performance charts and data plots.

## Results
The project evaluates model performance across several timeframes. Detailed results are saved in `comparative_results.json` and visualized in the `visualizations/` directory. Preliminary findings suggest that Random Forest and KNN provide high accuracy across multiple time-window configurations.
