

def test_model_mismatch_reads_codex_model():
    """A Codex player's served model is compared with codex_model, not the 'codex-cli/...' label."""
    from framework.runner import _build_response_meta

    class _A:
        def __init__(self, served):
            self.served = served

        def last_response_meta(self):
            return {"served_model": self.served}

    entry = {"player_version": "codex-cli/gpt-6-luna", "codex_model": "gpt-6-luna"}
    assert _build_response_meta(_A("gpt-6-luna"), entry, "public")["model_mismatch"] is False
    assert _build_response_meta(_A("gpt-6.1-sol"), entry, "public")["model_mismatch"] is True
