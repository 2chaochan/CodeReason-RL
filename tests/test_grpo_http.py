from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock

from grpo.backend import HTTPJudge
from grpo.common import load_data
from grpo.local_judge import JudgeApplication, handler_for
from codereason.sandbox.client import InfrastructureError


class DesktopBridgeChecks(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.token = "test-only-credential-" + "a" * 32
        self.token_file = Path(self.directory.name) / "token"
        self.token_file.write_text(self.token, encoding="utf-8")
        self.backend = Mock()
        self.backend.runtime = {"test_fixture": True}
        self.app = JudgeApplication(self.backend)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.app, self.token))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def test_health_alignment_and_known_task_dispatch(self):
        client = HTTPJudge(self.url, self.token_file)
        task = load_data()[0]["train"][0]
        self.backend.batch.return_value = [{"task_id": task["task_id"], "status": "pass"}]
        response = client.batch([("candidate text", task)])
        self.assertEqual(response[0]["status"], "pass")
        request = self.backend.batch.call_args.args[0][0]
        self.assertEqual(request[0], "candidate text")
        self.assertEqual(request[1]["tests"], task["tests"])

    def test_wrong_token_rejected(self):
        self.token_file.write_text("b"*43)
        with self.assertRaises(InfrastructureError):
            HTTPJudge(self.url, self.token_file)
        self.backend.batch.assert_not_called()

    def test_public_endpoint_rejected_before_connecting(self):
        for url in ("http://0.0.0.0:8765", "http://example.com", "http://127.0.0.1/x"):
            with self.assertRaises(ValueError):
                HTTPJudge(url, self.token_file)

    def test_unknown_task_and_infra_failure_have_no_model_reward(self):
        client = HTTPJudge(self.url, self.token_file)
        with self.assertRaises(InfrastructureError):
            client.batch([("text", {"task_id": "not_in_dataset"})])
        self.backend.batch.assert_not_called()
        self.backend.batch.side_effect = InfrastructureError("down")
        with self.assertRaises(InfrastructureError):
            client.batch([("text", load_data()[0]["train"][0])])

    def test_response_binding_rejected(self):
        client = HTTPJudge(self.url, self.token_file)
        self.backend.batch.return_value = [{"task_id": "another_task"}]
        with self.assertRaises(InfrastructureError):
            client.batch([("text", load_data()[0]["train"][0])])

    def test_different_source_rejected(self):
        self.app.health["grpo_code"] = {"wrong": "hash"}
        with self.assertRaises(InfrastructureError):
            HTTPJudge(self.url, self.token_file)

    def test_versioned_dispatch_uses_augmented_tests(self):
        client = HTTPJudge(self.url, self.token_file, "v2")
        task = next(r for r in load_data("v2")[0]["train"] if "original_tests_count" in r)
        self.backend.batch.return_value = [{"task_id": task["task_id"], "status": "pass"}]
        client.batch([("candidate text", task)])
        dispatched = self.backend.batch.call_args.args[0][0][1]
        self.assertGreater(len(dispatched["tests"]), 3)
        self.assertEqual(dispatched["tests"], task["tests"])
        self.assertEqual(client.identity["data"], load_data("v2")[1])
        self.assertEqual(client.identity["data_version"], "v2")

    def test_missing_version_or_wrong_version_digest_rejected(self):
        self.app.health["datasets"].pop("v2")
        with self.assertRaises(InfrastructureError):
            HTTPJudge(self.url, self.token_file, "v2")
        self.backend.batch.assert_not_called()
        with self.assertRaises(ValueError):
            self.app.evaluate({"items":[], "data_version":"v3"})

    def test_response_cannot_be_replayed_across_data_versions(self):
        client = HTTPJudge(self.url, self.token_file, "v2")
        task = load_data("v2")[0]["train"][0]
        client.rpc = Mock(return_value={"data_version":"v1", "request_sha256":"unused", "results":[]})
        with self.assertRaises(InfrastructureError):
            client.batch([("text", task)])


if __name__ == "__main__":
    unittest.main()
