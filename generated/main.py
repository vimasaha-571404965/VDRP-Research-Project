"""Main entry point for classification pipeline.

Usage: python main.py [--seed 42] [--data iris]

Runs the complete pipeline: data loading -> model training -> evaluation -> comparison.
"""


import json
import os

from data import load_iris, preprocess_data, set_seed
from model import logistic_regression_model_placeholder
from evaluate import accuracy_score, compare_results


def main():
    seed = 42
    dataset = 'iris'

    # Set seed for reproducibility
    set_seed(seed)

    # Load and preprocess data
    print(f'Loading {dataset} data...')
    X_train, X_test, y_train, y_test = load_iris()

    print(f'Preprocessing data...')
    X_train_scaled = preprocess_data(X_train, fit=True)
    X_test_scaled = preprocess_data(X_test, fit=False)

    # Train model
    print(f'Training model...')
    model = logistic_regression_model_placeholder()
    model.fit(X_train_scaled, y_train)

    # Evaluate
    print('Evaluating model...')
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    # Compare with paper claim
    print(f'Reporting results...')
    comparison = compare_results()

    print(f'Results:')
    print(f'  Accuracy: {acc:.4f}')
    print(f'  Paper claim: {comparison["claimed"]:.4f}')
    print(f'  Difference: {comparison["difference"]:.4f}')
    print(f'  Within tolerance (2%): {comparison["within_tolerance"]}')

    # Save results
    results = {
        'accuracy': acc,
        'claimed': comparison['claimed'],
        'difference': comparison['difference'],
        'seed': seed,
        'dataset': dataset,
        'assumptions': comparison['assumptions'],
    }

    output_path = os.path.join('.', 'metrics.json')
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f'Results saved to {output_path}')
    print(f'Full results: {json.dumps(results, indent=2)}')


if __name__ == '__main__':
    main()

# Model name for reference: logistic regression
