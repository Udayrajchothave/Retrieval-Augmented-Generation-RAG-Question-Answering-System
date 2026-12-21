# Strata | Multi-provider document Q&A

A single-user Streamlit workspace for asking questions about PDF, TXT and Markdown documents. Switch chat providers, control retrieval depth and check answers against the original passages. Qdrant stores vectors locally. **Ollama is optional.**

## Quick start on Windows

Install Python 3.12, extract the ZIP, then open PowerShell in the folder that contains `app.py`. Keep the hidden `.streamlit` directory. No separate database service is needed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://127.0.0.1:8501) if a browser does not launch. Repeat the last command on future runs. Stop with Ctrl+C.

### Linux and macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Choose a provider

Open the sidebar and select **Model provider**. Each cloud provider works with its own key and automatically selected chat and embedding models. Model access and rates depend on your account. Check the provider's dashboard before use.

| Provider | Default chat model | Automatic embeddings | Setup |
| --- | --- | --- | --- |
| Gemini | gemini-3.6-flash | gemini-embedding-2 | [Google AI Studio](https://aistudio.google.com/apikey) |
| Groq | openai/gpt-oss-20b | Local BGE Base English v1.5 | [Groq Console](https://console.groq.com/keys) |
| OpenAI | gpt-5.4-mini | text-embedding-3-small | [OpenAI Platform](https://platform.openai.com/api-keys) |
| Ollama | llama3.2:3b | nomic-embed-text | Optional local service |

1. Select **Gemini** or **OpenAI** for cloud-only inference with no model weight downloads. Paste your key into the masked field and press Enter. The application selects the models automatically.
2. Choose **Try example PDF** or **Browse files**. Inspect the extracted text. Selecting a file only parses it locally.
3. Click **Index document**. Cloud embeddings send extracted passages to the selected embedding provider. The Gemini path sends one request per chunk, so start small.
4. Ask “When does Jaipur open?” The fictional example says October on page 3. Expand the numbered passages to check the answer.
5. The inspector displays the latest successful run. Compare Retrieved chunks of 1 and 3. Chat questions are independent. Review citations because generated answers can be incorrect.

**Try without a key:** choose File search (no API) in the provider menu, upload a document and search for a keyword such as Jaipur. This reads one file locally and ranks matching passages by distinct word overlap. It does not call an API.

## Switching providers

Each provider uses a compatible embedding model and its own Qdrant collection. Switching providers changes the active document list. Index the file once per provider, then switch back to reuse its existing index. Removing a document deletes only its active collection copy. Clearing the chat or closing an upload retains indexed passages.

Groq automatically uses local BAAI/bge-base-en-v1.5 via FastEmbed. This model downloads on first use and is optimized for English. Gemini and OpenAI use cloud embeddings through the same API key. The selected models appear in the run inspector.

For fully local inference, start [Ollama](https://ollama.com/download), run `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`, and select Ollama. To reuse an earlier Strata index, point STRATA_DATA to its data folder while the old app is stopped.

Maintainers can update supported chat model defaults in `providers.py` if a provider retires a model. Embedding model changes must use a new collection to prevent mixing incompatible vectors.

## Keys and privacy

Use a masked field for the current session. Re-enter it when a provider control is recreated. For reuse, set environment variables or create a private `.streamlit/secrets.toml` file with only the keys you use. This file is ignored by Git. Never paste real credentials into README files, source code, screenshots or issues.

```toml
GEMINI_API_KEY = "replace-locally"
GROQ_API_KEY = "replace-locally"
OPENAI_API_KEY = "replace-locally"
```

Typed keys override environment variables, which override saved secrets. Restart after changing saved credentials. The app keeps the Qdrant index under `data/` by default. It stores filenames, extracted text and vectors unencrypted. Keep this app on localhost, use trusted files and avoid public deployment with a shared index or private keys. All documents in the active collection are eligible for retrieval. The chat provider receives the question and selected passages. Cloud embedding providers receive document text and queries. API charges may apply to both stages.

## Architecture and measurements

```mermaid
flowchart TD
    A[Document] --> B[Page-aware chunks]
    B --> C[Selected embedding model]
    D[Question] --> C
    C --> E[Qdrant cosine search]
    E --> F[Top K passages]
    F --> G[Selected chat API]
    D --> G
    G --> H[Answer and usage]
    F --> I[Evidence cards]
```

- Up to 1,000 characters per chunk with approximately 140 characters of overlap. New PDF pages start separate chunks. Exact duplicates are rejected within an index. Embeddings use 768 dimensions.
- Chunks created is the active collection size. Retrieved counts the passages sent to the chat model. Retrieved chunks ranges from 1 to 8. Cosine similarity is not a confidence score.
- Input, output and total reflect the latest successful chat API response. If the total is absent, the app adds input and output when both are available. A dash means unavailable. Embedding usage and cost are excluded. Elapsed time includes embedding the query, retrieval and generation.
- Configuration includes STRATA_DATA, STRATA_LLM for Ollama and OLLAMA_URL (default http://127.0.0.1:11434).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No AI prompt | Check the active collection and required API key. Index the selected document. |
| Groq 404 on old Llama 3.3 model | Use the updated app with its automatic openai/gpt-oss-20b default. The previous Llama model was retired. |
| 400, 401, 403 or 404 | Confirm the provider, API key and account access. Maintainers should check the configured model if it is retired. |
| 429 | Check quota, usage limits and billing. Retry later with a smaller document. |
| Local model download fails | Check network access or select Gemini or OpenAI. |
| No readable text | Use OCR on scans and export encrypted files as unlocked PDFs. Only extractable pages are indexed. |
| File rejected | Maximum 10 MB, 250 PDF pages and 500 chunks per file. Text files must use UTF-8. |
| Database locked | Close other processes using the same Qdrant directory. |

## Tests and live verification

Use the virtual environment's Python. In PowerShell replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python -m unittest -v
python check_models.py Gemini
```

The first command runs offline tests with real Qdrant, Streamlit AppTest and simulated model calls. GitHub Actions runs these on pushes and pull requests. The second command makes live requests with the sample PDF in a temporary index. Choose Gemini, Groq, OpenAI or Ollama. Cloud checks read an environment variable or prompt privately for a key. These checks may incur charges.

## Publish on GitHub

Create an empty repository and replace YOUR_USERNAME. Review staged files before committing.

```bash
git init -b main
git add .github .gitignore .streamlit/config.toml README.md requirements.txt app.py providers.py rag.py check_models.py test_providers.py test_rag.py Coffee-brief.pdf
git status
git commit -m "Add multi-provider Streamlit RAG with Qdrant and usage metrics"
git remote add origin https://github.com/YOUR_USERNAME/strata-rag.git
git push -u origin main
```
