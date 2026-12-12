import math
import os
import struct
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from runtime_config import load_env_file
from transcriber import CHUNK, RATE, main


def pcm_block(value):
    return struct.pack("=h", value) * CHUNK


class MicrophoneProbeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.env = Path(stack.enter_context(tempfile.TemporaryDirectory())) / ".env"
        stack.enter_context(patch.dict(os.environ, {
            "TRANSCRIPTION_BACKEND": "groq", "OSC_PORT": "invalid",
        }, clear=True))
        stack.enter_context(patch(
            "runtime_config.load_env_file", side_effect=partial(load_env_file, self.env),
        ))
        for name in ("load_runtime_config", "RealTimePipeline", "OscOutputPublisher"):
            unused = stack.enter_context(patch("transcriber." + name))
            self.addCleanup(unused.assert_not_called)

        self.stream = Mock()
        self.stream.get_read_available.return_value = CHUNK
        self.stream.read.return_value = pcm_block(16384)
        self.audio = Mock()
        self.audio.open.return_value = self.stream
        self.audio.get_default_input_device_info.return_value = {
            "index": 1, "name": "Studio microphone", "maxInputChannels": 1,
        }
        self.audio.get_device_count.return_value = 2
        self.audio.get_device_info_by_index.side_effect = lambda index: {
            "index": index, "name": f"Input {index}", "maxInputChannels": 1,
        }
        self.pyaudio = stack.enter_context(patch(
            "audio_sources._load_pyaudio",
            return_value=SimpleNamespace(paInt16=8, PyAudio=lambda: self.audio),
        ))

    def command(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_listing_needs_no_backend_or_valid_device_selection(self):
        os.environ["AUDIO_INPUT_DEVICE_INDEX"] = "invalid"
        code, out, err = self.command("--list-audio-devices")

        self.assertEqual(code, 0, err)
        self.assertIn("* [1] Input 1", out)
        self.audio.open.assert_not_called()
        self.audio.terminate.assert_called_once()

    def test_default_input_reports_five_levels_then_releases_the_stream(self):
        code, out, err = self.command("--test-mic")

        self.assertEqual(code, 0, err)
        self.assertIn("[1] Studio microphone", out)
        self.assertEqual(out.count("-6.0 dBFS"), 5)
        self.assertIn("[PASS]", out)
        self.audio.open.assert_called_once_with(
            format=8, channels=1, rate=RATE, input=True, input_device_index=1,
            frames_per_buffer=CHUNK,
        )
        self.assertEqual(self.stream.read.call_count, math.ceil(5 * RATE / CHUNK))
        self.stream.stop_stream.assert_called_once()
        self.stream.close.assert_called_once()
        self.audio.terminate.assert_called_once()

    def test_device_precedence_and_energy_reference_match_live_capture(self):
        self.env.write_text("AUDIO_INPUT_DEVICE_INDEX=4\nVAD_ENERGY_THRESHOLD=500\n")
        self.stream.read.return_value = pcm_block(500)
        for env_index, args, expected in (
            (None, [], 4), ("3", [], 3), ("invalid", ["--input-device", "0"], 0),
        ):
            with self.subTest(index=expected), patch.dict(os.environ):
                if env_index is not None:
                    os.environ["AUDIO_INPUT_DEVICE_INDEX"] = env_index
                code, out, err = self.command("--test-mic", *args)

                self.assertEqual(code, 0, err)
                self.assertIn(f"[{expected}] Input {expected}", out)
                self.assertIn("VAD_ENERGY_THRESHOLD=500", out)
                self.assertIn("[WARN]", out)
                self.assertNotIn("[PASS]", out)
                self.assertNotIn("VAD_ENERGY_THRESHOLD", os.environ)

    def test_digital_silence_is_not_a_successful_signal_check(self):
        self.stream.read.return_value = pcm_block(0)
        code, out, err = self.command("--test-mic")

        self.assertEqual(code, 1)
        self.assertIn("silence", out)
        self.assertIn("Check mute", err)
        self.stream.close.assert_called_once()

    def test_reports_both_pcm_limits_even_if_the_rest_is_silent(self):
        silence = [pcm_block(0)] * (math.ceil(5 * RATE / CHUNK) - 1)
        for value in (-32768, 32767):
            with self.subTest(value=value):
                self.stream.read.side_effect = [pcm_block(value), *silence]
                code, out, err = self.command("--test-mic")

                self.assertEqual(code, 0, err)
                self.assertIn("clipping", out)
                self.assertNotIn("[PASS]", out)

    def test_bad_probe_settings_fail_before_opening_a_microphone(self):
        for key, value in (
            ("AUDIO_INPUT_DEVICE_INDEX", "-1"),
            ("VAD_ENERGY_THRESHOLD", "nan"),
            ("VAD_ENERGY_THRESHOLD", "0"),
        ):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                code, _, err = self.command("--test-mic")
                self.assertEqual(code, 2)
                self.assertIn(key, err)
        self.pyaudio.assert_not_called()

    def test_other_modes_cannot_start_a_microphone_probe(self):
        for args in (
            ["--test-osc"], ["--replay", "input.wav"], ["--benchmark", "input.wav"],
            ["--list-audio-devices"], ["--diagnose"], ["--check-config"],
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit) as stopped:
                self.command("--test-mic", *args)
            self.assertEqual(stopped.exception.code, 2)
        self.pyaudio.assert_not_called()

    def test_unavailable_input_returns_an_actionable_error_without_retrying(self):
        self.audio.open.side_effect = OSError("device busy")
        code, _, err = self.command("--test-mic")

        self.assertEqual(code, 1)
        self.assertIn("device busy", err)
        self.assertIn("--list-audio-devices", err)
        self.audio.open.assert_called_once()
        self.audio.terminate.assert_called_once()
        self.stream.read.assert_not_called()

    def test_stalled_input_times_out_before_a_blocking_read(self):
        self.stream.get_read_available.return_value = CHUNK - 1
        with patch("audio_sources.time") as clock:
            clock.monotonic.side_effect = [0, float("inf")]
            code, _, err = self.command("--test-mic")

        self.assertEqual(code, 1)
        self.assertIn("timed out", err)
        self.stream.read.assert_not_called()
        self.stream.close.assert_called_once()
        self.audio.terminate.assert_called_once()

    def test_capture_failures_and_interrupts_release_the_device(self):
        for failure, expected in (
            (OSError("input lost"), 1), (b"", 1), (b"\0", 1), (KeyboardInterrupt(), 130),
        ):
            with self.subTest(failure=failure):
                self.stream.reset_mock()
                self.audio.reset_mock()
                self.stream.read.side_effect = [failure]
                code, out, err = self.command("--test-mic")
                self.assertEqual(code, expected, out + err)
                self.stream.close.assert_called_once()
                self.audio.terminate.assert_called_once()

    def test_interrupt_while_opening_also_releases_the_interface(self):
        self.audio.open.side_effect = KeyboardInterrupt()
        code, _, _ = self.command("--test-mic")

        self.assertEqual(code, 130)
        self.audio.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
