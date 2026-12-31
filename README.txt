# Premiere Remover — first backend package

## Included
- `index.html`: your existing dark minimal website, connected to the API
- `app.py`: FastAPI backend using the `rembg` U2Net model
- `requirements.txt`, `Dockerfile`: deployment files for Hugging Face Spaces (Docker)

## Free limit
Default: 5 successful background removals per browser client per UTC day.
Change the server environment variable `DAILY_LIMIT` to another number.
The API returns HTTP 429 and a daily-limit message when exhausted.

## Deploy backend on Hugging Face Spaces
1. Create a new Space at https://huggingface.co/new-space
2. Choose **Docker** as the Space SDK. CPU Basic is enough to try it, but the model may be slow or memory-limited.
3. Upload `app.py`, `requirements.txt`, and `Dockerfile` to the Space repository.
4. Wait for the build to finish. Visit the Space's `https://<space-name>.hf.space/` URL; it should return service status JSON.
5. In `index.html`, replace `https://YOUR-HUGGINGFACE-SPACE.hf.space` in `API_BASE` with your exact Space URL.
6. Host `index.html` on your website/static hosting and test image upload + removal.

## Notes / limitations
- The free Space can sleep, restart, or be resource-limited; the first request may take time. This is not guaranteed always-on hosting.
- Usage is tracked in SQLite on the backend by a hashed browser-generated client ID. Users can clear browser storage or use another browser/device to get another quota. This is a basic MVP, not strong account-based abuse prevention.
- SQLite usage may reset if the host replaces/restarts its ephemeral container storage. For durable quotas, attach persistent storage or move usage tracking to a hosted database.
- The backend currently returns transparent PNG files. It does not implement premium accounts, payments, ad placement, or video processing yet.
- Keep your API URL public but don't place secret API keys in the HTML.
