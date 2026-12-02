import os
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from pythonosc.osc_message import OscMessage

from runtime_config import load_env_file
from transcriber import main


class OscProbeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.env_file = Path(directory.name) / ".env"
        environment = patch.dict(
            os.environ, {"TRANSCRIPTION_BACKEND": "groq"}, clear=True,
        )
        environment.start()
        self.addCleanup(environment.stop)
        loader = patch(
            "runtime_config.load_env_file",
            side_effect=partial(load_env_file, self.env_file),
        )
        loader.start()
        self.addCleanup(loader.stop)
        pipeline = patch(
            "transcriber.RealTimePipeline",
            side_effect=AssertionError("The OSC test must not start the live pipeline"),
        )
        pipeline.start()
        self.addCleanup(pipeline.stop)

    def test_sends_only_a_sample_transcript_to_the_configured_receiver(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(3.0)
            host, port = receiver.getsockname()
            for source in ("file", "environment"):
                with self.subTest(source=source), patch.dict(os.environ):
                    file_port = port if source == "file" else "invalid"
                    self.env_file.write_text(
                        f"OSC_IP={host}\nOSC_PORT={file_port}\n",
                        encoding="utf-8",
                    )
                    if source == "environment":
                        os.environ["OSC_PORT"] = str(port)
                    stdout = StringIO()
                    with redirect_stdout(stdout):
                        self.assertEqual(main(["--test-osc"]), 0)

                    message = OscMessage(receiver.recv(1024))
                    self.assertEqual(message.address, "/partial_text")
                    self.assertEqual(message.params, ["Voice-to-visual OSC test"])
                    self.assertIn(f"to {host}:{port}", stdout.getvalue())
                    self.assertIn("confirm receipt", stdout.getvalue())
                    self.assertNotIn("OSC_IP", os.environ)

            receiver.setblocking(False)
            with self.assertRaises(BlockingIOError):
                receiver.recv(1024)

    def test_invalid_destination_fails_before_opening_a_socket(self):
        for setting in ("OSC_IP=", "OSC_PORT=invalid", "OSC_PORT=65536"):
            with self.subTest(setting=setting):
                self.env_file.write_text(setting + "\n", encoding="utf-8")
                stderr = StringIO()
                with (
                    redirect_stderr(stderr),
                    patch("transcriber.OscOutputPublisher") as publisher,
                ):
                    self.assertEqual(main(["--test-osc"]), 2)
                self.assertIn(setting.split("=")[0], stderr.getvalue())
                publisher.assert_not_called()

    def test_a_local_send_error_is_reported_and_the_publisher_is_closed(self):
        stderr = StringIO()
        publisher = Mock()
        publisher.send.return_value = False
        with (
            redirect_stderr(stderr),
            patch("transcriber.OscOutputPublisher", return_value=publisher) as create,
        ):
            self.assertEqual(main(["--test-osc"]), 1)
        create.assert_called_once_with("127.0.0.1", 7000)
        publisher.close.assert_called_once_with()
        self.assertIn("Could not send OSC text to 127.0.0.1:7000", stderr.getvalue())

    def test_cannot_send_a_probe_when_another_mode_is_requested(self):
        for mode in (["--diagnose"], ["--check-config"], ["--replay", "input.wav"]):
            with (
                self.subTest(mode=mode),
                redirect_stderr(StringIO()),
                patch("transcriber.OscOutputPublisher") as publisher,
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(["--test-osc", *mode])
                self.assertEqual(raised.exception.code, 2)
                publisher.assert_not_called()
