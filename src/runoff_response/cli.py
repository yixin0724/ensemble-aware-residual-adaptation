"""Command line entry points use explicit data and output directories."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog='runoff-response')
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('fit', help='Run one job from a frozen training plan')
    predict = commands.add_parser('predict', help='Evaluate one locked fitted model')
    for command in (train, predict):
        command.add_argument('--data', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--index', type=int, required=True)
        command.add_argument('--code-root', type=Path, default=Path(__file__).resolve().parents[2])
    train.add_argument('--plan', type=Path, required=True)
    predict.add_argument('--lock', type=Path, required=True)
    predict.add_argument('--phase', choices=('calibration', 'development'), required=True)
    args = parser.parse_args()
    if args.command == 'fit':
        from .training import fit
        fit(args.data, args.output, args.plan, args.index, args.code_root)
    elif args.command == 'predict':
        from .prediction import predict_job
        predict_job(args.data, args.output, args.lock, args.index, args.phase, args.code_root)
