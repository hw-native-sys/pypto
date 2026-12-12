# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Consumed surface of ``simpler_setup.elf_parser``."""

from pathlib import Path

ELF_TEXT_POLICY_VERSION: int
MAX_TEXT_ALIGNMENT: int

class ExtractedText(bytes):
    @property
    def alignment(self) -> int: ...
    @classmethod
    def _from_bytes(cls, data: bytes, alignment: int) -> ExtractedText: ...

def extract_text_section(obj_input: str | Path | bytes) -> ExtractedText: ...

__all__ = ["ELF_TEXT_POLICY_VERSION", "ExtractedText", "MAX_TEXT_ALIGNMENT", "extract_text_section"]
