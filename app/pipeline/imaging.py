from __future__ import annotations

import io
from typing import List

from PIL import Image


def downscale_image(data: bytes, max_height: int = 2000) -> bytes:
    with Image.open(io.BytesIO(data)) as img:
        if img.height <= max_height:
            return data
        ratio = max_height / float(img.height)
        new_size = (int(img.width * ratio), max_height)
        img = img.resize(new_size)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def chunk_pages(pages: List[str], size: int) -> List[List[str]]:
    return [pages[i : i + size] for i in range(0, len(pages), size)]
