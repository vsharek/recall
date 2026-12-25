"""
make_sample_pdf.py - create a small text PDF to test document Q&A.

    python tests/make_sample_pdf.py            # writes tests/sample_vedinc_lab_guide.pdf

The PDF is written by hand (raw PDF syntax), so no extra library is needed.
It contains facts a model could NOT know on its own (e.g. the lab's VM name),
which makes it easy to prove that answers really come from the document.
"""

from pathlib import Path

PAGES = [
    [
        "VedInc GPU Lab Guide - November Batch",
        "",
        "Page 1: Lab virtual machine",
        "The lab virtual machine is called nov-gpu-vm-01.",
        "It runs in the resource group rg-nov-ai-lab in the Central India region.",
        "The VM size is Standard_NC4as_T4_v3 with one NVIDIA Tesla T4 GPU.",
        "The T4 GPU has 16 GB of GPU memory.",
        "Students connect with SSH using the username azureuser.",
    ],
    [
        "Page 2: Network rules",
        "The virtual network is vnet-nov-lab with the address space 10.50.0.0/16.",
        "The GPU subnet is snet-gpu with the range 10.50.1.0/24.",
        "The network security group nsg-gpu allows SSH on port 22 only from the",
        "classroom public IP address. Port 11434 used by Ollama is never opened.",
    ],
    [
        "Page 3: Cost rules",
        "The lab budget is 40 US dollars per student for the whole month.",
        "Always deallocate the VM at the end of every class.",
        "Stopping the app with Ctrl+C does not stop Azure billing.",
        "The instructor checks Cost Management every Friday.",
    ],
]


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    objs: list[bytes] = []
    n_pages = len(pages)
    # 1 catalog, 2 pages, 3 font, then (page, content) pairs
    page_ids = [4 + 2 * i for i in range(n_pages)]
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        content_id = page_ids[i] + 1
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        ops = ["BT", "/F1 13 Tf", "16 TL", "60 740 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    here = Path(__file__).parent
    (here / "sample_vedinc_lab_guide.pdf").write_bytes(build_pdf(PAGES))
    # A PDF with no text at all (like a scanned image) - the app must reject it politely.
    (here / "sample_no_text.pdf").write_bytes(build_pdf([[]]))
    # A broken file that only pretends to be a PDF.
    (here / "sample_corrupted.pdf").write_bytes(b"%PDF-1.4\nthis is not really a pdf")
    print("Wrote sample PDFs to", here)
