"""Command-line entry points and isolated release checks."""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyQt inference app for intrusion detection.")
    parser.add_argument(
        "--config",
        default="config/inference.yaml",
        help="Path to inference config YAML.",
    )
    parser.add_argument(
        "--scan-cameras",
        action="store_true",
        help="Scan and print available camera indexes, then exit.",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Check Qt, video and both bundled models in isolation."
    )
    parser.add_argument(
        "--require-gpu", action="store_true", help="Fail self-test if either model runs on CPU."
    )
    parser.add_argument(
        "--check-model-pack", action="store_true", help="Exercise optional S/M weights in self-test"
    )
    parser.add_argument("--require-batch", action="store_true", help="Test native masks and TensorRT batches")
    parser.add_argument(
        "--require-video-gpu", action="store_true", help="Test hardware H.264 decode in a separate process"
    )
    parser.add_argument("--measure-pair", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.require_batch and not args.self_test:
        parser.error("--require-batch requires --self-test")
    if args.require_video_gpu and not args.self_test:
        parser.error("--require-video-gpu requires --self-test")
    if args.require_gpu and not args.self_test:
        parser.error("--require-gpu requires --self-test")
    return args


def self_test(app, window_type, check_pack=False, video_gpu=False, require_batch=False):
    from monitor.release_check import verify

    return verify(app, window_type, check_pack, video_gpu, require_batch)
