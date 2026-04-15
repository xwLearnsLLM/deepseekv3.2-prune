from __future__ import annotations

from deepseekv32_prune.calib_data import CalibrationRecord
from deepseekv32_prune.calib_encode import encode_records


def test_encode_records_wraps_prompt_in_user_message() -> None:
    captured = []

    def fake_encode_messages(messages, **kwargs):
        captured.append((messages, kwargs))
        return "PROMPT"

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            assert text == "PROMPT"
            assert add_special_tokens is False
            return [11, 12]

    token_ids = encode_records(
        [CalibrationRecord(kind="prompt", prompt="hello")],
        tokenizer=FakeTokenizer(),
        encode_messages_fn=fake_encode_messages,
        max_seq_len=8,
    )

    assert token_ids == [[11, 12]]
    assert captured[0][0] == [{"role": "user", "content": "hello"}]
