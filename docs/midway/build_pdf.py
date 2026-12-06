"""Render report.html to TrustBand_Midway_Report.pdf with headless Microsoft Edge (Windows) and check it is 1 page.

usage: python docs/midway/build_pdf.py [preview.png]
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGE = next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", shutil.which("msedge")] if p and Path(p).exists()), None)


def main():
    src, pdf = HERE / "report.html", HERE / "TrustBand_Midway_Report.pdf"
    if EDGE is None:
        sys.exit("Microsoft Edge not found: open report.html in a browser and print it to PDF instead.")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                    "--no-first-run", f"--print-to-pdf={pdf}", src.as_uri()], check=True, capture_output=True)
    import pypdfium2 as pdfium  # only needed for the page check / preview

    doc = pdfium.PdfDocument(str(pdf))
    print(f"{pdf.name}: {len(doc)} page(s), {pdf.stat().st_size / 1024:.0f} KB")
    if len(sys.argv) > 1:
        doc[0].render(scale=2).to_pil().save(sys.argv[1])
    if len(doc) != 1:
        sys.exit("report is longer than one page")


if __name__ == "__main__":
    main()
