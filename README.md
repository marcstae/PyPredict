I have updated the README.md to reflect all the new features, including the new command-line arguments and instructions on how to run the unit tests.

Here's the updated README.md:
Markdown

# PyPredict

PyPredict is a Python script that leverages the ARIMA (AutoRegressive Integrated Moving Average) time series forecasting model to predict the time of the next event. This tool processes a list of past event times, evaluates the model's accuracy, and outputs the predicted time of the next event.

## Requirements

- Python 3.6 or higher
- NumPy
- pandas
- pmdarima
- scikit-learn
- joblib

## Installation

Clone the repository:
```bash
git clone [https://github.com/marcstae/PyPredict.git](https://github.com/marcstae/PyPredict.git)
```

Install the required Python packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the script by providing a list of past event times in hh:mm format.
Basic Usage

```bash
python predict_next_event.py 09:00 10:30 12:00 13:30
```

### Advanced Usage with Command-Line Arguments

PyPredict now supports several command-line arguments for more advanced use cases:
    --input-file: Provide a file with one timestamp per line.
    --test-size: Set the proportion of data for testing (e.g., 0.3 for 30%).
    --output-file: Save the results to a JSON file.
    --save-model: Save the trained ARIMA model for later use.
    --load-model: Load a previously saved model to make new predictions without retraining.

Example: Reading from a file and saving the output
```bash
python predict_next_event.py --input-file events.txt --output-file results.json
```

Example: Using a different test size and saving the model
```bash
python predict_next_event.py 09:00 10:30 12:00 13:30 --test-size 0.25 --save-model my_model.pkl
```

Example: Loading a model to make a new prediction
```bash
python predict_next_event.py 09:00 10:30 12:00 13:30 --load-model my_model.pkl
```

The script will display the Mean Absolute Error on the test data and the predicted time of the next event.

Mean Absolute Error on Test Data: 5.20 minutes
The predicted time of the next event: 15:00

## Running Tests

To ensure everything is working as expected, you can run the included unit tests:
```bash
python test_predict_next_event.py
```