# Optional service setup

These settings are for the person running the local app. You can leave all of them unset to use the library, search, lessons and local exports.

## Cloud processing for short editions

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
| `CANON_EMBED_URL` | Endpoint for explicitly enabled remote search indexing. |
| `CANON_ALLOW_REMOTE_INDEX=1` | Opts in to sending library passages and questions to the configured search endpoint during search. |
| `CANON_EMBED_REVISION` | Pin the worker's exact model commit hash. Unverified or stale responses trigger local reindexing. |
| `CANON_BATCH_SIZE` | Local indexing batch size from 1 to 256, default 32. |
| `CANON_GPU_TOKEN` | Supplies an optional credential to the remote endpoints. Keep it out of source control. |
| `CANON_EMBEDDER=hash` | Uses local hash vectors and skips remote embedding requests. |

Leave both remote URLs unset to keep these features on the device. The book processing selector does not change their configuration.

### Local embeddings

If PyTorch, Transformers and the cached all-MiniLM-L6-v2 model with a known revision are available, the app can use MiniLM. Otherwise the local hash index works out of the box. Search shows the current backend. Remote search requires explicit configuration of all three indexing settings and a compatible worker. The worker must return the requested model, revision and preprocessing version. The unified textbook job never submits text or files to this worker.
