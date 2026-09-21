"""Cheap guards for the saved-artifact benchmark entry point."""

from __future__ import annotations

import pytest

from scripts.run_saved_benchmark import check_server


class FakeResponse:
    def __init__(self, model_id):
        self.model_id = model_id

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": [{"id": self.model_id}]}


class FakeSession:
    def __init__(self, model_id):
        self.model_id = model_id

    def get(self, url, timeout):
        assert url.endswith("/v1/models")
        assert timeout > 0
        return FakeResponse(self.model_id)


def test_server_model_identity_is_checked():
    check_server(
        FakeSession("/home/user/lora_bench-Q4_K_M.gguf"), "http://localhost:8090", "Q4_K_M.gguf"
    )
    with pytest.raises(RuntimeError, match="did not identify"):
        check_server(FakeSession("other-model.gguf"), "http://localhost:8090", "Q4_K_M.gguf")
