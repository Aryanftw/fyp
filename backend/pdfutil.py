"""Tiny dependency-free helpers: fuzzy plate match + multi-line challan PDF (D25)."""


def levenshtein(a: str, b: str) -> int:
    a, b = (a or "").upper(), (b or "").upper()
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if not la:
        return lb
    if not lb:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[lb]


def fuzzy_match(query: str, plate: str, max_dist: int = 2) -> bool:
    """True if normalized query matches plate within max_dist edits or substring."""
    q = (query or "").upper().replace(" ", "")
    p = (plate or "").upper().replace(" ", "")
    if not q or not p:
        return False
    if q in p or p in q:
        return True
    # sliding window for long plates
    if len(p) > len(q):
        best = min(levenshtein(q, p[i:i + len(q)]) for i in range(len(p) - len(q) + 1))
        return best <= max_dist
    return levenshtein(q, p) <= max_dist


def _esc(s: str) -> str:
    return (s or "").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _jpeg_to_rgb(jpeg: bytes, max_w: int) -> tuple:
    """Normalize JPEG bytes to RGB baseline-JPEG + (w, h), downscaled to max_w.

    Re-encoding through PIL guarantees DeviceRGB correctness (OpenCV writes
    YCbCr JFIFs which bare DCTDecode embeds can misrender). Returns
    (bytes, w, h); raises on any failure (caller falls back to text-only).
    """
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return buf.getvalue(), im.width, im.height


def _build_pdf(title_ops: list, images: list) -> bytes:
    """Assemble a minimal valid PDF (with xref) from content-stream ops and
    JPEG XObjects. images: list of (name, jpeg_bytes, w, h)."""
    objs = []
    # 1 catalog, 2 pages, 3 page, 4 contents, 5 font, 6.. images
    img_names = [nm for nm, _, _, _ in images]
    xobj = (" ".join(f"/{nm} {6 + i} 0 R" for i, nm in enumerate(img_names)))
    page = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 5 0 R >> /XObject << {xobj} >> >> "
            f"/Contents 4 0 R >>")
    objs += ["<</Type/Catalog/Pages 2 0 R>>",
             "<</Type/Pages/Kids[3 0 R]/Count 1>>",
             page]
    stream = "\n".join(title_ops).encode("latin-1", "replace")
    objs.append(f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
                + stream + b"\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for _, data, w, h in images:
        objs.append((f"<< /Type /XObject /Subtype /Image /Width {w} "
                     f"/Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
                     f"/Filter /DCTDecode /Length {len(data)} >>\nstream\n").encode("latin-1")
                    + data + b"\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + (body if isinstance(body, bytes) else body.encode("latin-1", "replace")) + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer<</Size {len(objs) + 1}/Root 1 0 R>>\n"
            f"startxref\n{xref}\n%%EOF").encode()
    return out


def challan_pdf_bytes(cid: int, violation_id: int, vtype: str, plate: str,
                      amount: int, status: str, ts: str, camera_id=None,
                      plate_status: str = "", model_version: str = "",
                      evidence_jpeg: bytes | None = None,
                      plate_jpeg: bytes | None = None) -> bytes:
    """E-challan PDF with embedded evidence photos (no reportlab needed).

    evidence_jpeg: full annotated violation frame; plate_jpeg: plate crop.
    Either may be None/bytes — failures degrade to text-only, never raise.
    """
    lines = [
        "TRAFFIC E-CHALLAN",
        f"Challan #{cid}  |  Status: {status}",
        f"Violation #{violation_id} : {vtype}",
        f"Plate: {plate or 'UNREADABLE'}  ({plate_status or 'unreadable'})",
        f"Amount: Rs.{amount}",
        f"Date: {ts}  |  Camera: {camera_id if camera_id is not None else '-'}",
        f"Model: {model_version or '-'}",
        f"QR: CHALLAN:{cid}:V{violation_id}:{plate or 'NA'}",
    ]
    ops = ["BT /F1 14 Tf 40 800 Td (TRAFFIC E-CHALLAN) Tj ET"]
    y = 778
    for ln in lines[1:]:
        ops.append(f"BT /F1 10 Tf 40 {y} Td ({_esc(ln)}) Tj ET")
        y -= 19

    images = []
    try:
        if evidence_jpeg:
            data, w, h = _jpeg_to_rgb(evidence_jpeg, max_w=515)
            dw, dh = w, h
            if dh > 330:                      # fit evidence zone
                dw, dh = round(dw * 330 / dh), 330
            x, top = 40, y - 12
            ops.append(f"BT /F1 10 Tf 40 {top} Td (EVIDENCE PHOTO) Tj ET")
            ops.append(f"q {dw} 0 0 {dh} {x} {top - 8 - dh} cm /ImEv Do Q")
            images.append(("ImEv", data, w, h))
            y = top - 8 - dh - 24
    except Exception:
        pass
    try:
        if plate_jpeg:
            data, w, h = _jpeg_to_rgb(plate_jpeg, max_w=300)
            dw, dh = w, h
            if dh > 110:
                dw, dh = round(dw * 110 / dh), 110
            if y < 140:                       # keep plate caption on-page
                dw, dh = round(dw * 0.7), round(dh * 0.7)
            x, top = 40, y - 12
            ops.append(f"BT /F1 10 Tf 40 {top} Td (PLATE CROP) Tj ET")
            ops.append(f"q {dw} 0 0 {dh} {x} {top - 8 - dh} cm /ImPl Do Q")
            images.append(("ImPl", data, w, h))
            y = top - 8 - dh - 24
    except Exception:
        pass
    if not images:
        ops.append(f"BT /F1 10 Tf 40 {y} Td "
                   f"(Evidence photos unavailable for this violation.) Tj ET")
        y -= 22
    ops.append(f"BT /F1 9 Tf 40 40 Td "
               f"(Verify at officer dashboard. Pay/contest within 30 days.) Tj ET")
    return _build_pdf(ops, images)
