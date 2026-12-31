# Cartoon Identifier

A small Flask web app that identifies cartoon characters, animated series, and movies from an uploaded image using Google Gemini (`gemini-3.5-flash-lite`) via `google-genai`.

## Features
- Upload a **JPG**, **PNG**, or **WEBP** image (up to 12 MB) with instant preview.
- In-memory Pillow validation: verifies the file is a real image, auto-rotates upright, resizes to max `1024px`, and saves as a fresh JPEG with hidden metadata (like GPS location) stripped. Photos are never stored.
- Structured JSON response via Pydantic (`clues`, `is_cartoons`, `what_it_shows`, `could_also_be`, `name`, `confidence`, `description`, `character`, `series`, `creator`, `origin`, `category`).
- Clear error messages for wrong file type, oversized files, no internet connection, and free-tier limits (`429`).

## Setup & Run (Windows CMD)
1. Create a `.env` file in the project folder with your key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
2. Install dependencies and start the server:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install -r requirements.txt
   python app.py
   ```
3. Open `http://127.0.0.1:5000` in your browser.
"# cartoon_identifier" 
