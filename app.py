import base64
import io
import os
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree

from dotenv import load_dotenv
import cairosvg
import fitz  # pymupdf
import streamlit as st
from openai import OpenAI
from PIL import Image


DEFAULT_SVG_PNG_SIZE = 1024

# Streamlit doesn't automatically load .env.
# Load .env from this app folder so OPENAI_API_KEY is available.
load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)

BASE_PROMPT = """Minimalist flat icon logo inspired by modern ERP UI (Odoo 18 style). No gradients, only solid colors.

Design: three nested rounded arches, evenly spaced, smooth rounded caps, consistent stroke thickness. Geometric precision, perfectly aligned and centered. The shape suggests a notebook, layered documents, or signal waves.

Style: ultra-clean, flat, vector style. No shadows, no glow, no 3D, no reflections, no texture.

Colors: each arc uses a single solid color from a muted palette:
    deep purple (#7C4DFF)
    indigo (#5C6BC0)
    magenta (#EC407A)
optional accent: soft blue #42A5F5

No color blending, no gradients.

Background: fully transparent (PNG), no background, no outer shadow.

Composition: centered, balanced, high contrast, optimized for app/module icon visibility at small sizes.
Quality: sharp vector edges, high resolution, anti-aliased, smooth curves.

Return BOTH:
- SVG (raw SVG markup, no markdown, no backticks) with transparent background.
- PNG is derived from the SVG (handled by the app, not the model).
"""


def _b64encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _extract_first_svg_block(svg_text: str) -> str:
    """
    Models sometimes wrap SVG in text. Extract the first well-formed <svg ...>...</svg>.
    """
    svg_text = svg_text.strip()
    if svg_text.startswith("<svg"):
        return svg_text
    match = re.search(r"(<svg[\s\S]*?</svg>)", svg_text, re.IGNORECASE)
    if not match:
        raise ValueError("Could not find SVG block in model output.")
    return match.group(1)


def _sanitize_and_validate_svg(svg_text: str) -> str:
    """
    Very strict sanitizer: no scripts/events. Allow only SVG tags typically used for vector icons.
    """
    if "<script" in svg_text.lower():
        raise ValueError("SVG contains <script>.")
    if re.search(r"\son\w+\s*=", svg_text, flags=re.IGNORECASE):
        raise ValueError("SVG contains inline event handlers (on*).")

    # Remove XML declaration if present
    svg_text = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", svg_text).strip()

    # Parse XML
    try:
        root = ElementTree.fromstring(svg_text)
    except ElementTree.ParseError as e:
        raise ValueError(f"SVG is not valid XML: {e}") from e

    tag_whitelist = {
        "svg",
        "g",
        "metadata",
        "text",
        "tspan",
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polyline",
        "polygon",
        "defs",
        "style",
        "title",
    }

    # Namespaced tags come as '{ns}tag'
    for el in root.iter():
        raw_tag = el.tag
        tag = raw_tag.split("}")[-1].lower()
        if tag not in tag_whitelist:
            raise ValueError(f"Disallowed SVG tag: {tag}")

    return svg_text


def _svg_to_png_bytes(svg_text: str, size: int = DEFAULT_SVG_PNG_SIZE) -> bytes:
    """
    Rasterize SVG into transparent PNG bytes.
    """
    png_bytes = io.BytesIO()
    cairosvg.svg2png(
        bytestring=svg_text.encode("utf-8"),
        write_to=png_bytes,
        output_width=size,
        output_height=size,
        background_color="transparent",
    )
    return png_bytes.getvalue()


def _read_docx_text(file_bytes: bytes) -> str:
    import docx

    doc = docx.Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(parts[:60]).strip()


def _read_txt_text(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")[:4000].strip()


def _pdf_first_page_to_png_bytes(file_bytes: bytes) -> bytes:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page = doc.load_page(0)
    # 2x upscale for crisp edges
    mat = fitz.Matrix(2, 2)
    pix = page.get_pixmap(matrix=mat, alpha=True)
    return pix.tobytes("png")


def _prepare_media_for_vision(
    client: OpenAI, uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Convert uploads into vision media (images) and optional text context for the model.
    Returns:
      - vision_inputs: list of OpenAI input_image blocks
      - extracted_text: combined text from docs (for prompt context)
    """
    vision_inputs: List[Dict[str, Any]] = []
    extracted_text_chunks: List[str] = []

    for f in uploaded_files:
        file_bytes = f.read()
        file_name = f.name.lower()

        # Images
        if file_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            b64 = _b64encode_bytes(file_bytes)
            ext = file_name.split(".")[-1]
            mime = {
                "png": "image/png",
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
            }.get(ext, f"image/{ext}")
            vision_inputs.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{b64}",
                }
            )
            continue

        # PDF -> first page image
        if file_name.endswith(".pdf"):
            try:
                png_bytes = _pdf_first_page_to_png_bytes(file_bytes)
                b64 = _b64encode_bytes(png_bytes)
                vision_inputs.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{b64}",
                    }
                )
            except Exception as e:
                extracted_text_chunks.append(f"[PDF parse failed: {e}]")
            continue

        # DOCX -> text only
        if file_name.endswith(".docx"):
            try:
                extracted_text_chunks.append(_read_docx_text(file_bytes))
            except Exception as e:
                extracted_text_chunks.append(f"[DOCX parse failed: {e}]")
            continue

        # TXT -> text only
        if file_name.endswith(".txt"):
            extracted_text_chunks.append(_read_txt_text(file_bytes))
            continue

        extracted_text_chunks.append(f"[Unsupported file type: {f.name}]")

    extracted_text = "\n".join([c for c in extracted_text_chunks if c]).strip()
    return vision_inputs, extracted_text


def _extract_keywords_and_mapping(
    client: OpenAI, vision_inputs: List[Dict[str, Any]], extracted_text: str
) -> Dict[str, Any]:
    """
    Use vision to extract short keywords / a short mapping into the arches metaphor.
    """
    user_parts: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "From the input images/documents: extract up to 6 keywords about the theme/subject "
                "(e.g., finance, HR, approvals, knowledge, documents). "
                "Then propose how to map them to the arches metaphor (1-2 sentences). "
                "Return JSON with keys: keywords (array of strings), mapping (string). "
                f"Document text context (may be empty): {extracted_text[:1500]}"
            ),
        }
    ]

    # vision_inputs are created by this app as: {'type': 'input_image', 'image_url': 'data:...'}
    for v in vision_inputs:
        if v.get("type") == "input_image" and isinstance(v.get("image_url"), str):
            user_parts.append({"type": "image_url", "image_url": {"url": v["image_url"]}})

    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an assistant that summarizes uploaded visual/document content "
                    "into short keywords and a 1-2 sentence mapping to the metaphor "
                    "of three nested rounded arches (notebook/docs/signal waves). "
                    "Do NOT output SVG. Output ONLY JSON."
                ),
            },
            {"role": "user", "content": user_parts},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    # Parse JSON from the model output
    match = re.search(r"\{[\s\S]*\}", content)
    if not match:
        raise ValueError("Could not parse JSON keywords output.")
    import json

    return json.loads(match.group(0))


def _generate_svg_from_prompt(
    client: OpenAI, keywords: List[str], mapping: str, user_prompt: str
) -> str:
    combined_prompt = (
        f"{BASE_PROMPT}\n\n"
        f"User prompt:\n{user_prompt}\n\n"
        f"Extracted keywords: {keywords}\n"
        f"Mapping to arches metaphor: {mapping}\n\n"
        "Important: Return ONLY valid raw SVG markup. No markdown, no commentary. "
        "Use transparent background. Use the muted palette with the three solid colors "
        "deep purple (#7C4DFF), indigo (#5C6BC0), magenta (#EC407A). "
        "If you need a 4th accent, optionally use soft blue (#42A5F5). "
        "Must be icon-friendly at small sizes; centered and perfectly aligned."
    )

    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
        messages=[
            {"role": "system", "content": "Return only SVG markup, nothing else."},
            {"role": "user", "content": combined_prompt},
        ],
    )
    svg_raw = resp.choices[0].message.content or ""
    svg = _extract_first_svg_block(svg_raw)
    return _sanitize_and_validate_svg(svg)


def _client_from_env() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment.")
    return OpenAI(api_key=api_key)


@dataclass
class GenerationResult:
    svg_text: str
    png_bytes: bytes


def generate_logo(
    uploaded_files,
    user_prompt: str,
) -> GenerationResult:
    client = _client_from_env()
    vision_inputs, extracted_text = _prepare_media_for_vision(client, uploaded_files)
    keywords_payload = _extract_keywords_and_mapping(client, vision_inputs, extracted_text)
    svg_text = _generate_svg_from_prompt(
        client,
        keywords=keywords_payload.get("keywords", []),
        mapping=keywords_payload.get("mapping", ""),
        user_prompt=user_prompt,
    )
    png_bytes = _svg_to_png_bytes(svg_text)
    return GenerationResult(svg_text=svg_text, png_bytes=png_bytes)


def main() -> None:
    st.set_page_config(page_title="Odoo Logo Generator (SVG+PNG)", layout="wide")

    st.title("Odoo 18-style Logo Generator (SVG + Transparent PNG)")
    st.caption("Upload a logo image or a document, and generate a minimalist Odoo-inspired icon.")

    user_prompt_default = BASE_PROMPT
    prompt_value = st.text_area(
        "Prompt (optional override)",
        value=user_prompt_default,
        height=140,
    )

    uploaded = st.file_uploader(
        "Upload images and/or documents",
        type=["png", "jpg", "jpeg", "webp", "pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Generate", type="primary", disabled=not uploaded):
        if not uploaded:
            st.warning("Please upload at least one file.")
            return

        with st.spinner("Generating..."):
            try:
                result = generate_logo(uploaded, prompt_value.strip())
            except Exception as e:
                st.error(f"Failed: {e}")
                return

        st.subheader("Preview")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**SVG (raw)**")
            st.code(result.svg_text, language="xml")
        with col2:
            st.markdown("**PNG (transparent)**")
            st.image(result.png_bytes, use_column_width=True)

        st.subheader("Download")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download SVG",
                data=result.svg_text.encode("utf-8"),
                file_name="odoo_logo.svg",
                mime="image/svg+xml",
            )
        with dl2:
            st.download_button(
                "Download PNG",
                data=result.png_bytes,
                file_name="odoo_logo.png",
                mime="image/png",
            )


if __name__ == "__main__":
    main()

