# Changelog

## 1.1.1 (2026-12-09)

Fixes only: the API and the results do not change.

- **RapidOCR 3.10.1 and later: every reading with RapidOCR failed** (`RapidOCR failed: 'tuple' object has no
  attribute 'argmax'`). Since 3.10.1 the recognizer asks its session only for the best character of each column
  and its probability, and the decoding that keeps the spaces between words needs the whole output. The
  recognizer gives it the whole output again, as up to RapidOCR 3.10.0, so the spaces are still kept. Without
  Tesseract installed there was no OCR at all; with it, Tesseract read everything instead.
- **Pillow 10.1 is the minimum** (`pillow>=10.1,<14`, it said 10.0): the image that loads RapidOCR is drawn with
  `ImageFont.load_default(size=...)`, which exists since Pillow 10.1. With 10.0 no OCR could be loaded.
- The unit tests read a line with the real RapidOCR, so that a release of it that breaks the reading shows up
  without running the integration tests.

## 1.1.0 (2026-12-02)

- A scanned PDF page is read as it was scanned: at its resolution up to `pdf_dpi`, and a JPEG decoded as the file
  is (`pdf_scan_native`).
- Papers scanned side by side are read one after another, and `line.paper` and `page.papers` say which paper each
  line is on.
- `OCR.read_region` and `OCR.page_image`, also as shortcuts.
- The OCR the shortcuts share is not inherited by a forked process.

## 1.0.0 (2026-11-08)

First public release. Extracts the text of any file (images, PDF, Office, OpenDocument, HTML, email, Outlook, EPUB,
ZIP) picking the right OCR engine for each situation, with the same output whatever engine is used. Runs on CPU.
