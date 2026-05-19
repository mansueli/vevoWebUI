import re

import torch


def format_chat_prompt(messages, add_assistant_token):
    """
    Convert the messages list into the Qwen chat template format.

    Args:
        messages: A list of messages containing role and content.
        add_assistant_token: Whether to add assistant token at the end.

    Returns:
        str: The formatted prompt string.
    """
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if msg != messages[-1] or role != "assistant":
            prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        else:
            prompt += f"<|im_start|>{role}\n{content}"

    if messages[-1]["role"] != "assistant" and add_assistant_token:
        prompt += "<|im_start|>assistant\n"

    return prompt


def gen_chat_prompt(text, add_assistant_token, follow_prosody_instruction):
    if follow_prosody_instruction:
        synthesis_instruction = (
            "User will provide you with a text. Please first generate a good "
            "prosodic instruction, then vocalize the text based on it."
        )
    else:
        synthesis_instruction = (
            "User will provide you with a text. Please vocalize it with natural "
            "expression."
        )

    template = [
        {
            "role": "system",
            "content": synthesis_instruction,
        },
        {
            "role": "user",
            "content": text,
        },
    ]
    return format_chat_prompt(template, add_assistant_token)


def gen_chat_response(prosody_ids, content_style_ids, is_full_response=True):
    if prosody_ids is not None:
        prosody_text = "".join([f"<|prosody_{int(item)}|>" for item in prosody_ids])
        prosody_text = "<|prosody_start|>" + prosody_text + "<|prosody_end|>"
    else:
        prosody_text = ""

    if content_style_ids is not None:
        content_style_text = "".join(
            [f"<|content_style_{int(item)}|>" for item in content_style_ids]
        )
    else:
        content_style_text = ""

    if is_full_response:
        return (
            prosody_text
            + "<|content_style_start|>"
            + content_style_text
            + "<|content_style_end|>"
            + "<|im_end|>"
        )

    return prosody_text + "<|content_style_start|>" + content_style_text


def extract_content_style_ids(text):
    pattern = r"<\|content_style_(\d+)\|>"
    matches = re.findall(pattern, text)
    return torch.tensor([int(match) for match in matches], dtype=torch.long)