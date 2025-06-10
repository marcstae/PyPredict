import argparse
import json
import sys
import re
import joblib
import numpy as np
import pandas as pd
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error

class PyPredict:
    """
    A class to predict the time of the next event using an ARIMA model.
    """

    def __init__(self, event_times, test_size=0.2):
        """
        Initializes the PyPredict class.

        Args:
            event_times (list): A list of past event times in 'hh:mm' format.
            test_size (float): The proportion of the dataset to reserve for testing.
        """
        self.event_times = event_times
        self.test_size = test_size
        self.time_series = self._preprocess_data()
        self.model = None

    def _preprocess_data(self):
        """
        Converts a list of time strings to a pandas Series of minutes.
        """
        for time in self.event_times:
            if not re.match(r'^([01]\d|2[0-3]):([0-5]\d)$', time):
                raise ValueError(f"Invalid time format: {time}. Please use 'hh:mm' format.")
        return pd.Series([int(time.split(':')[0]) * 60 + int(time.split(':')[1]) for time in self.event_times])

    def _train_test_split(self):
        """
        Splits the time series into training and testing sets.
        """
        split_index = int(len(self.time_series) * (1 - self.test_size))
        return self.time_series[:split_index], self.time_series[split_index:]

    def train(self):
        """
        Trains the ARIMA model on the training data.
        """
        train_data, _ = self._train_test_split()
        print("Finding optimal ARIMA model...")
        self.model = auto_arima(train_data, seasonal=False, trace=False,
                                error_action='ignore', suppress_warnings=True, stepwise=True)
        print("Model training complete.")
        print(f"Optimal ARIMA model: {self.model.order}")

    def evaluate(self):
        """
        Evaluates the model on the test set and returns the Mean Absolute Error.
        """
        _, test_data = self._train_test_split()
        if not test_data.empty:
            predictions = self.model.predict(n_periods=len(test_data))
            mae = mean_absolute_error(test_data, predictions)
            return mae
        return None

    def predict_next(self):
        """
        Predicts the time of the next event.
        """
        next_event_minutes = self.model.predict(n_periods=1)[0]
        return f'{int(next_event_minutes // 60):02d}:{int(next_event_minutes % 60):02d}'

    def save_model(self, path):
        """
        Saves the trained model to a file.
        """
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    def load_model(self, path):
        """
        Loads a trained model from a file.
        """
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")

def main():
    """
    Main function to run the prediction script.
    """
    parser = argparse.ArgumentParser(description="Predict the next event time using an ARIMA model.")
    parser.add_argument('event_times', nargs='*', help="List of past event times in hh:mm format.")
    parser.add_argument('--input-file', help="Path to a file containing event times, one per line.")
    parser.add_argument('--test-size', type=float, default=0.2,
                        help="Proportion of the data to use for testing (e.g., 0.2 for 20%%). "
                             "This is a value between 0.0 and 1.0. Default is 0.2.")
    parser.add_argument('--output-file', help="Path to save the prediction results in JSON format.")
    parser.add_argument('--save-model', help="Path to save the trained model.")
    parser.add_argument('--load-model', help="Path to load a pre-trained model.")

    args = parser.parse_args()

    event_times = args.event_times
    if args.input_file:
        with open(args.input_file, 'r') as f:
            event_times.extend([line.strip() for line in f])

    if not event_times:
        print("Error: No event times provided. Please provide times as arguments or using --input-file.")
        sys.exit(1)

    try:
        predictor = PyPredict(event_times, args.test_size)

        if args.load_model:
            predictor.load_model(args.load_model)
        else:
            predictor.train()

        mae = predictor.evaluate()
        if mae is not None:
            print(f"Mean Absolute Error on Test Data: {mae:.2f} minutes")

        next_event_time = predictor.predict_next()
        print(f"The predicted time of the next event: {next_event_time}")

        # Save output to files
        if args.output_file:
            output_data = {
                'predicted_next_event': next_event_time,
                'mae_minutes': round(mae, 2) if mae is not None else None,
                'model_order': predictor.model.order,
            }
            with open(args.output_file, 'w') as f:
                json.dump(output_data, f, indent=4)
            print(f"Results saved to {args.output_file}")

        # This part is for the GitHub Action to work
        with open('output.txt', 'w') as f:
            f.write(next_event_time)

        if args.save_model:
            predictor.save_model(args.save_model)

    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()