# PDF Translator (Local CPU)

A Python script to translate the text content of a PDF file to a styled HTML document. This version uses local Hugging Face `transformers` models to perform the translation directly on your machine using the CPU.

## Features

- Extracts text and images from a PDF file.
- Translates text to a user-specified language using local `Helsinki-NLP` models.
- Intelligently filters out full-page scans and small decorative images.
- Renders the output as a clean, readable HTML file with translated text and extracted images.

## Dependencies

The script relies on the following Python libraries:

- `torch`
- `transformers`
- `Pillow`
- `PyMuPDF`
- `sentencepiece`
- `sacremoses`

## Setup

1.  **Create a Python virtual environment:**
    ```bash
    python3 -m venv venv
    ```

2.  **Activate the environment:**
    ```bash
    source venv/bin/activate
    ```

3.  **Install the required libraries:**
    ```bash
    pip install torch transformers Pillow PyMuPDF sentencepiece sacremoses
    ```

## Usage

Once the setup is complete, run the script from your terminal:

```bash
python3 translator.py <input.pdf> <output.html> --lang <language_code>
```

### Arguments

-   `<input.pdf>`: (Required) The path to the PDF file you want to translate.
-   `<output.html>`: (Required) The name of the HTML file to be created.

### Options

-   `--lang <language_code>`: (Optional) The target language for the translation (e.g., `en`, `fr`, `es`). Defaults to `it` (Italian) if not provided.

### Example

```bash
python3 translator.py "my-document.pdf" "translation_it.html" --lang it
```
