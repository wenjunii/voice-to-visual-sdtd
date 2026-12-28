import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import setup_codex


class CodexSetupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "project checkout"
        self.root.mkdir()
        self.config = self.root / ".codex" / "config.toml"

    def run_setup(self, *args):
        output = io.StringIO()
        with (
            patch.object(setup_codex, "PROJECT_ROOT", self.root),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            code = setup_codex.main(args)
        return code, output.getvalue()

    def test_preview_and_created_file_contain_only_the_two_project_defaults(self):
        code, preview = self.run_setup("--show")
        self.assertEqual(code, 0)
        self.assertEqual(preview, 'model = "gpt-6.3-astra"\nmodel_reasoning_effort = "xhigh"\n')
        self.assertFalse(self.config.parent.exists())

        code, message = self.run_setup()
        self.assertEqual(code, 0, message)
        self.assertEqual(self.config.read_bytes(), preview.encode("utf-8"))

    def test_existing_settings_are_neither_printed_nor_replaced(self):
        self.config.parent.mkdir()
        original = b'model = "my-private-choice"\r\n'
        self.config.write_bytes(original)
        for args in ((), ("--show",)):
            with self.subTest(args=args):
                code, message = self.run_setup(*args)
                self.assertEqual(code, 0)
                self.assertNotIn("my-private-choice", message)
                self.assertEqual(self.config.read_bytes(), original)

    def test_refuses_redirected_settings_directory(self):
        with patch.object(Path, "resolve", return_value=self.root.parent):
            code, message = self.run_setup()
        self.assertEqual(code, 1)
        self.assertIn("linked", message)
        self.assertFalse(self.config.parent.exists())

    def test_occupied_directory_path_is_an_error(self):
        self.config.parent.write_text("keep", encoding="utf-8")
        code, _ = self.run_setup()
        self.assertEqual(code, 1)
        self.assertEqual(self.config.parent.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
