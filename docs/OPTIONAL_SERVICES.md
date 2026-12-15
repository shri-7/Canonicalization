# Optional service setup

These settings are for the person running the local app. You can leave all of them unset to use the library, search, lessons and local exports.

## Cloud processing for selected books

The **Cloud processing** option uses private Kaggle notebooks. Activate the same virtual environment used to run the app. On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`. On macOS and Linux, use `source .venv/bin/activate`.

```sh
python -m pip install -r requirements-kaggle.txt
kaggle auth login
python app.py
```

Complete sign-in in the browser. Keep credentials with the CLI, outside the repository. The app reads the signed-in account and checks the current allowance only when cloud processing is requested. Use **Check again** to refresh a failed check.

A confirmed request creates a private notebook containing a ranking script and numerical sentence features. It requests a T4 and can use CPU if CUDA is unavailable. Queue time and accelerator access depend on the account and provider. The reader checks pending requests every 20 seconds while open. Reopen the item in **My books** after a restart. Remove the notebook from your account separately after downloading the result. Deleting a local source does not delete the remote notebook.

## Optional answers and search

**Get an answer** can use a local llama.cpp server on port 8080 or Ollama on port 11434. Start a compatible model separately. Use `CANON_OLLAMA_MODEL` to select an installed model.

| Environment variable | Effect |
| --- | --- |
| `CANON_LLM_URL` | Sends the question and excerpts to a remote chat completion endpoint before attempting a local model. |
| `CANON_LLM_MODEL` | Selects the model for the remote answer service. |
| `CANON_EMBED_URL` | Sends raw text and queries to a remote embedding endpoint for indexing and search. |
| `CANON_GPU_TOKEN` | Supplies an optional credential to the remote endpoints. Keep it out of source control. |
| `CANON_EMBEDDER=hash` | Uses local hash vectors and skips remote embedding requests. |

Leave both remote URLs unset to keep these features on the device. The book processing selector does not change their configuration.
