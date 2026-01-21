#!/usr/bin/env python3
"""
PyPredict - Advanced Event Time Prediction

Command-line interface for predicting future event times using
multiple statistical forecasting models.
"""

import argparse
import json
import sys
import logging
from typing import List, Optional

from pypredict import EventPredictor
from pypredict.exceptions import PyPredictError
from pypredict.logger import setup_logger


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict the next event time using advanced time series forecasting.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with ARIMA model
  python predict_next_event.py 09:00 10:30 12:00 13:30

  # Use exponential smoothing model
  python predict_next_event.py 09:00 10:30 12:00 --model exponential_smoothing

  # Read from file and save results
  python predict_next_event.py --input-file events.txt --output-file results.json

  # Include confidence intervals
  python predict_next_event.py 09:00 10:30 12:00 --confidence

  # Predict multiple future events
  python predict_next_event.py 09:00 10:30 12:00 --n-events 3

  # Perform cross-validation
  python predict_next_event.py 09:00 10:30 12:00 13:30 15:00 --cross-validate

  # Show detailed analysis
  python predict_next_event.py 09:00 10:30 12:00 --analysis

  # Save and load models
  python predict_next_event.py 09:00 10:30 12:00 --save-model my_model.pkl
  python predict_next_event.py 09:00 10:30 12:00 --load-model my_model.pkl
        """
    )

    # Input options
    input_group = parser.add_argument_group('Input Options')
    input_group.add_argument(
        'event_times',
        nargs='*',
        help="List of past event times in HH:MM format"
    )
    input_group.add_argument(
        '--input-file',
        help="Path to a file containing event times, one per line"
    )

    # Model options
    model_group = parser.add_argument_group('Model Options')
    model_group.add_argument(
        '--model',
        choices=['arima', 'exponential_smoothing', 'moving_average'],
        default='arima',
        help="Forecasting model to use (default: arima)"
    )
    model_group.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help="Proportion of data for testing, 0.0-1.0 (default: 0.2)"
    )

    # Prediction options
    pred_group = parser.add_argument_group('Prediction Options')
    pred_group.add_argument(
        '--n-events',
        type=int,
        default=1,
        help="Number of future events to predict (default: 1)"
    )
    pred_group.add_argument(
        '--confidence',
        action='store_true',
        help="Include confidence intervals in predictions"
    )
    pred_group.add_argument(
        '--confidence-level',
        type=float,
        default=0.95,
        help="Confidence level for intervals, 0.0-1.0 (default: 0.95)"
    )

    # Analysis options
    analysis_group = parser.add_argument_group('Analysis Options')
    analysis_group.add_argument(
        '--analysis',
        action='store_true',
        help="Show detailed statistical analysis"
    )
    analysis_group.add_argument(
        '--cross-validate',
        action='store_true',
        help="Perform cross-validation"
    )
    analysis_group.add_argument(
        '--cv-splits',
        type=int,
        default=5,
        help="Number of cross-validation splits (default: 5)"
    )

    # Output options
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument(
        '--output-file',
        help="Path to save prediction results in JSON format"
    )
    output_group.add_argument(
        '--save-model',
        help="Path to save the trained model"
    )
    output_group.add_argument(
        '--load-model',
        help="Path to load a pre-trained model"
    )
    output_group.add_argument(
        '--verbose',
        action='store_true',
        help="Enable verbose logging"
    )
    output_group.add_argument(
        '--quiet',
        action='store_true',
        help="Suppress all output except errors"
    )
    output_group.add_argument(
        '--log-file',
        help="Path to save log output"
    )

    return parser.parse_args()


def collect_event_times(args: argparse.Namespace) -> List[str]:
    """Collect event times from arguments and/or file."""
    event_times = list(args.event_times) if args.event_times else []

    if args.input_file:
        try:
            with open(args.input_file, 'r') as f:
                file_times = [line.strip() for line in f if line.strip()]
                event_times.extend(file_times)
        except FileNotFoundError:
            print(f"Error: Input file not found: {args.input_file}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error reading input file: {e}", file=sys.stderr)
            sys.exit(1)

    if not event_times:
        print("Error: No event times provided. Use event times as arguments or --input-file.", file=sys.stderr)
        sys.exit(1)

    return event_times


def print_analysis(analysis: dict, logger: logging.Logger) -> None:
    """Print detailed analysis information."""
    logger.info("\n" + "=" * 60)
    logger.info("EVENT PATTERN ANALYSIS")
    logger.info("=" * 60)

    stats = analysis['statistics']
    logger.info(f"\nEvent Statistics:")
    logger.info(f"  Total Events: {stats['total_events']}")

    if stats['mean_interval'] is not None:
        logger.info(f"  Mean Interval: {stats['mean_interval']:.2f} minutes")
        logger.info(f"  Median Interval: {stats['median_interval']:.2f} minutes")
        logger.info(f"  Std Deviation: {stats['std_interval']:.2f} minutes")
        logger.info(f"  Min Interval: {stats['min_interval']:.2f} minutes")
        logger.info(f"  Max Interval: {stats['max_interval']:.2f} minutes")

    pattern = analysis['pattern_info']
    if pattern.get('pattern_detected'):
        logger.info(f"\nPattern Information:")
        logger.info(f"  Pattern Type: {pattern['pattern_type']}")
        logger.info(f"  Consistency Score: {pattern['consistency_score']:.2%}")

    if analysis.get('model_info'):
        model_info = analysis['model_info']
        logger.info(f"\nModel Information:")
        logger.info(f"  Model Type: {model_info['model_type']}")
        logger.info(f"  Training Samples: {model_info['training_samples']}")
        if model_info.get('parameters'):
            logger.info(f"  Parameters: {model_info['parameters']}")

    logger.info("=" * 60 + "\n")


def print_predictions(result: dict, logger: logging.Logger) -> None:
    """Print prediction results."""
    predictions = result['predictions']

    if len(predictions) == 1:
        logger.info(f"\n🎯 Next Event Prediction: {predictions[0]}")
    else:
        logger.info(f"\n🎯 Next {len(predictions)} Event Predictions:")
        for i, pred in enumerate(predictions, 1):
            logger.info(f"  Event {i}: {pred}")

    if result.get('confidence_intervals'):
        logger.info(f"\nConfidence Intervals ({result['confidence_level']:.0%}):")
        for i, ci in enumerate(result['confidence_intervals'], 1):
            if len(predictions) > 1:
                logger.info(f"  Event {i}: [{ci['lower']} - {ci['upper']}]")
            else:
                logger.info(f"  [{ci['lower']} - {ci['upper']}]")


def main() -> int:
    """Main entry point for the CLI."""
    args = parse_arguments()

    # Setup logging
    log_level = logging.WARNING if args.quiet else (logging.DEBUG if args.verbose else logging.INFO)
    logger = setup_logger(
        level=log_level,
        log_file=args.log_file,
        use_colors=not args.quiet
    )

    try:
        # Collect event times
        event_times = collect_event_times(args)
        logger.info(f"Loaded {len(event_times)} event times")

        # Create predictor
        predictor = EventPredictor(
            event_times=event_times,
            model_type=args.model,
            test_size=args.test_size
        )

        # Load or train model
        if args.load_model:
            logger.info(f"Loading model from {args.load_model}")
            predictor.load_model(args.load_model)
        else:
            predictor.train()

        # Show analysis if requested
        if args.analysis:
            analysis = predictor.get_analysis()
            print_analysis(analysis, logger)

        # Evaluate on test set
        if args.test_size > 0:
            metrics = predictor.evaluate()
            if metrics:
                logger.info(f"\nTest Set Evaluation:")
                logger.info(f"  MAE:  {metrics['mae']:.2f} minutes")
                logger.info(f"  RMSE: {metrics['rmse']:.2f} minutes")
                if metrics.get('mape'):
                    logger.info(f"  MAPE: {metrics['mape']:.2f}%")

        # Cross-validation if requested
        cv_results = None
        if args.cross_validate:
            cv_results = predictor.cross_validate(n_splits=args.cv_splits)
            if 'error' not in cv_results:
                logger.info(f"\nCross-Validation Results ({cv_results['n_splits']} splits):")
                logger.info(f"  Mean MAE:  {cv_results['mae_mean']:.2f} ± {cv_results['mae_std']:.2f} minutes")
                logger.info(f"  Mean RMSE: {cv_results['rmse_mean']:.2f} ± {cv_results['rmse_std']:.2f} minutes")

        # Make predictions
        result = predictor.predict_next(
            n_events=args.n_events,
            return_confidence=args.confidence,
            confidence_level=args.confidence_level
        )

        print_predictions(result, logger)

        # Save output to JSON if requested
        if args.output_file:
            output_data = {
                'predictions': result,
                'model_type': args.model,
                'model_info': predictor.model.get_model_info(),
            }

            if args.test_size > 0:
                metrics = predictor.evaluate()
                if metrics:
                    output_data['evaluation'] = metrics

            if cv_results:
                output_data['cross_validation'] = cv_results

            if args.analysis:
                output_data['analysis'] = predictor.get_analysis()

            with open(args.output_file, 'w') as f:
                json.dump(output_data, f, indent=2)
            logger.info(f"\n✓ Results saved to {args.output_file}")

        # Save output.txt for GitHub Action compatibility
        with open('output.txt', 'w') as f:
            f.write(result['predictions'][0])

        # Save model if requested
        if args.save_model:
            predictor.save_model(args.save_model)
            logger.info(f"✓ Model saved to {args.save_model}")

        return 0

    except PyPredictError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nOperation cancelled by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
