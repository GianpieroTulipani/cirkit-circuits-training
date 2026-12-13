import contextlib
import io
import unittest
from unittest.mock import patch

import torch

from scripts import evaluate_image_circuit as training
from scripts import run_learning_curves as launcher


class InitializationOptionsTests(unittest.TestCase):
    def test_training_passes_noise_options_to_cirkit(self):
        samples = torch.zeros(4, 4, dtype=torch.uint8)
        for scale in (None, 0.0, 2.0):
            with self.subTest(sum_noise_scale=scale):
                argv = ["train", "--use-estimated-weights", "--input-noise-scale", "0.2"]
                if scale is not None:
                    argv.extend(["--sum-noise-scale", str(scale)])
                with (
                    patch("sys.argv", argv),
                    patch.object(
                        training,
                        "load_discrete_image_dataset",
                        return_value=(samples, samples, samples, (1, 2, 2)),
                    ),
                    patch.object(
                        training, "image_data", side_effect=RuntimeError("stop at build")
                    ) as build,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaisesRegex(RuntimeError, "stop at build"):
                        training.main()
                config = build.call_args.kwargs["initialization"]
                self.assertEqual(config.input_noise_scale, 0.2)
                self.assertEqual(config.sum_noise_scale, scale)

    def test_noise_defaults_preserve_existing_runs(self):
        args = training.build_parser().parse_args([])
        self.assertEqual(args.input_noise_scale, 2.0)
        self.assertIsNone(args.sum_noise_scale)

    def test_legacy_cli_alias_uses_canonical_configuration_name(self):
        parser = training.build_parser()
        legacy = parser.parse_args(["--noise-scale", "0.3", "--sum-noise-scale", "0.0"])
        canonical = parser.parse_args(["--input-noise-scale", "0.3", "--sum-noise-scale", "0.0"])
        self.assertEqual(vars(legacy), vars(canonical))
        self.assertNotIn("noise_scale", vars(legacy))
        output = io.StringIO()
        with (
            patch("sys.argv", ["launch", "--noise-scale", "0.3", "--dry-run", "--list-commands"]),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(launcher.main(), 0)
        self.assertIn("--input-noise-scale 0.3", output.getvalue())
        self.assertNotIn("--noise-scale", output.getvalue())

    def test_both_entry_points_reject_invalid_noise_before_running(self):
        for entry in (training.main, launcher.main):
            for option in ("--input-noise-scale", "--noise-scale", "--sum-noise-scale"):
                for value in ("-1", "nan", "inf", "-inf"):
                    with self.subTest(entry=entry, option=option, value=value):
                        with (
                            patch("sys.argv", ["run", f"{option}={value}"]),
                            contextlib.redirect_stderr(io.StringIO()),
                        ):
                            with self.assertRaises(SystemExit) as result:
                                entry()
                        self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
