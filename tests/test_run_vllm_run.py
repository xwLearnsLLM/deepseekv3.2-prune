from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


RUN_PATH = Path("/root/wangxuan/deepseekv3.2-prune/run_vllm/run.py")


def load_run_module():
    fake_vllm = types.SimpleNamespace(__path__=["/tmp/fake-vllm"])
    original = sys.modules.get("vllm")
    sys.modules["vllm"] = fake_vllm
    try:
        spec = importlib.util.spec_from_file_location("run_vllm_run", RUN_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        if original is None:
            sys.modules.pop("vllm", None)
        else:
            sys.modules["vllm"] = original


def test_build_chat_prompts_wraps_strings_with_official_message_shape() -> None:
    module = load_run_module()
    calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    def fake_encode_messages(messages, **kwargs):
        calls.append((messages, kwargs))
        return f"encoded::{messages[0]['content']}"

    encoded = module.build_chat_prompts(
        ["hello", "1 + 2 = ?"],
        encode_messages_fn=fake_encode_messages,
    )

    assert encoded == ["encoded::hello", "encoded::1 + 2 = ?"]
    assert calls == [
        (
            [{"role": "user", "content": "hello"}],
            {
                "thinking_mode": "chat",
                "drop_thinking": True,
                "add_default_bos_token": True,
            },
        ),
        (
            [{"role": "user", "content": "1 + 2 = ?"}],
            {
                "thinking_mode": "chat",
                "drop_thinking": True,
                "add_default_bos_token": True,
            },
        ),
    ]
