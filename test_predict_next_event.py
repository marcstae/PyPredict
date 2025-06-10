import unittest
import os
from unittest.mock import patch, mock_open
from predict_next_event import PyPredict

class TestPyPredict(unittest.TestCase):

    def setUp(self):
        self.event_times = ['10:00', '11:30', '13:00', '14:30', '16:00']
        self.predictor = PyPredict(self.event_times, test_size=0.2)

    def test_preprocess_data_valid(self):
        time_series = self.predictor._preprocess_data()
        self.assertEqual(len(time_series), 5)
        self.assertEqual(time_series.iloc[0], 600)

    def test_preprocess_data_invalid(self):
        with self.assertRaises(ValueError):
            PyPredict(['10:00', '25:00'])

    def test_train_test_split(self):
        train, test = self.predictor._train_test_split()
        self.assertEqual(len(train), 4)
        self.assertEqual(len(test), 1)

    def test_train_and_predict(self):
        self.predictor.train()
        self.assertIsNotNone(self.predictor.model)
        prediction = self.predictor.predict_next()
        self.assertIsInstance(prediction, str)
        self.assertRegex(prediction, r'^\d{2}:\d{2}$')

    def test_evaluate(self):
        self.predictor.train()
        mae = self.predictor.evaluate()
        self.assertIsInstance(mae, float)

    def test_save_and_load_model(self):
        self.predictor.train()
        model_path = 'test_model.pkl'
        self.predictor.save_model(model_path)
        self.assertTrue(os.path.exists(model_path))

        new_predictor = PyPredict(self.event_times)
        new_predictor.load_model(model_path)
        self.assertIsNotNone(new_predictor.model)
        os.remove(model_path)

    @patch('argparse.ArgumentParser.parse_args')
    @patch('builtins.open', new_callable=mock_open, read_data='09:00\n10:30')
    def test_main_with_file_input(self, mock_file, mock_args):
        # Mock command-line arguments
        mock_args.return_value = argparse.Namespace(
            event_times=[],
            input_file='events.txt',
            test_size=0.5,
            output_file=None,
            save_model=None,
            load_model=None
        )

        # Since main() can call sys.exit, we patch it
        with patch('sys.exit') as mock_exit:
            with patch('builtins.print') as mock_print:
                # We need to add this import inside the test function where we use main
                from predict_next_event import main
                main()
                # Check that our mock file was opened
                mock_file.assert_called_with('events.txt', 'r')
                # Check if the exit was not called
                mock_exit.assert_not_called()


if __name__ == '__main__':
    unittest.main()