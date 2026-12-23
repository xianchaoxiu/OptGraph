import os
import unittest
from unittest.mock import patch

import local_config


class LocalConfigTests(unittest.TestCase):
    def test_file_values_do_not_enter_the_process_environment(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(local_config, "_FILE_SETTINGS", {
            "OPENAI_API_KEY": "fake-local-key",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
        }):
            self.assertEqual(local_config.require_api_key("OPENAI_API_KEY"), "fake-local-key")
            self.assertEqual(local_config.openai_base_url(), "https://example.invalid/v1")
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            self.assertNotIn("OPENAI_API_KEY", local_config.solver_environment())

    def test_shell_values_override_file_but_keys_stay_out_of_solver(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-shell-key", "PATH": "example"}, clear=True), patch.object(
            local_config, "_FILE_SETTINGS", {"OPENAI_API_KEY": "fake-local-key"},
        ):
            self.assertEqual(local_config.require_api_key("OPENAI_API_KEY"), "fake-shell-key")
            self.assertEqual(local_config.solver_environment(), {"PATH": "example"})

    def test_missing_key_error_names_the_setting(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(local_config, "_FILE_SETTINGS", {}):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                local_config.require_api_key("OPENAI_API_KEY")
