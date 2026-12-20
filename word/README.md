# Optional editable Word export

Compile the PDF from the repository root with `bash paper/build.sh` first so the reference and citation files are available. Install Pandoc, Python 3, PyMuPDF and python-docx. Run from this directory.

```bash
python convert.py ../paper
python format_doc.py
```

This export is tailored to the current manuscript and the compiled citation order. It retains editable math and tables, with plots rendered from source PDFs. Review pagination and citation placement in your Word version after editing. The LaTeX source and its PDF are the authoritative paper.
