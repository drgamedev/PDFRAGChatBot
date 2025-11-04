# Hugging Face Spaces Deployment

Deploy the Streamlit UI on Hugging Face Spaces and point it to a running backend.

1. Create a new **Streamlit Space** named `pdf-rag-chatbot-pro`.
2. Upload the repository contents and set the Space SDK to Streamlit.
3. In **Settings → Secrets**, add:
   - `BACKEND_URL` – public URL of the FastAPI API (Render/Railway).
   - `ADMIN_PASSWORD` – password to unlock the admin dashboard.
4. The default entry point is `app/main.py`. Spaces automatically runs `streamlit run app/main.py`.
5. (Optional) For closed demos, set **Visibility** to “Private” and share with stakeholders.

The backend cannot run inside Spaces; deploy it separately (e.g., Render or Railway) and reuse the same git repository.
