from typing import List, Union, cast
from vllm.entrypoints.chat_utils import (ChatCompletionMessageParam,
                                         apply_hf_chat_template,
                                         apply_mistral_chat_template,
                                         parse_chat_messages,
                                         resolve_chat_template_content_format)
from vllm.transformers_utils.tokenizer import MistralTokenizer
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.utils import is_list_of


def update_config(config, **kwargs):
    if isinstance(config, (tuple, list)):
        for c in config:
            update_config(c, **kwargs)
    else:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
            elif "." in k:
                # allow --some_config.some_param=True
                config_name, param_name = k.split(".")
                if type(config).__name__ == config_name:
                    if hasattr(config, param_name):
                        setattr(config, param_name, v)
                    else:
                        # In case of specialized config we can warn user
                        print(f"Warning: {config_name} does not accept parameter: {k}")


def make_message(question, tokenizer):
    message = [{
        "role": "user",
        "content": f"{question}"
    }]
    return tokenizer.apply_chat_template(conversation=message, add_generation_prompt=True, tokenize=False)
