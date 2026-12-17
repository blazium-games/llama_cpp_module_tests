# llama_cpp_module_tests

Autowork test suite for the Blazium `llama_cpp` module (`modules/llama_cpp`).

## Supported Engine Branches

- `blazium_4.8`

## Test Coverage

| Test Suite | Target Classes | Coverage Highlights |
|---|---|---|
| `tests/test_llama_cpp_singleton.gd` | `LlamaCpp`, `LlamaCppExportPlugin` | ClassDB registration, singleton API surface, `PoolingType` & `SplitMode` enums, `llama_cpp/*` project settings defaults, `verbose_logging`, unloaded defaults, invalid/missing library error paths, `validate_runtime()` diagnostics, `validate_model_file()` GGUF header & split-shard validation |
| `tests/test_llama_cpp_model.gd` | `LlamaCppModel` | RefCounted API surface, unloaded defaults (`is_loaded`, metadata, `tokenize`, `detokenize`, `apply_chat_template`, `unload`), missing/corrupt GGUF `load_from_file()` error handling |
| `tests/test_llama_cpp_session.gd` | `LlamaCppSession` | Node API surface, all 5 generation signals (`generation_started`, `token_generated`, `generation_completed`, `generation_failed`, `generation_cancelled`), `get_optimal_thread_count()`, sampling property defaults & clamping, chat history copy isolation, unattached error paths (`attach_model`, `generate`, `chat`, `*_async`, state files, LoRA) |
| `tests/test_llama_cpp_embeddings.gd` | `LlamaCppEmbeddings` | RefCounted API surface, pure-C++ `cosine_similarity()` edge cases (identical, scaled, orthogonal, opposite, mismatched, zero, empty), unattached `attach_model`/`embed`/`embed_batch` error paths |
| `tests/test_llama_cpp_live.gd` | `LlamaCpp`, `LlamaCppModel`, `LlamaCppSession`, `LlamaCppEmbeddings` | Env-var gated (`LLAMA_CPP_LIB`, `LLAMA_CPP_MODEL`) live runtime load, model load, tokenize/detokenize round-trip, sync/async generation, chat, cancel, and embeddings (marked `pending` when env vars are unset) |

## Running Locally

```bash
blazium --headless --path . -s run_tests.gd
```

With JUnit output:

```bash
blazium --headless --path . -s run_tests.gd --aw-junit=results/junit.xml
```

### Enabling Live Runtime / Model Tests

Set `LLAMA_CPP_LIB` (directory or shared library path) and `LLAMA_CPP_MODEL` (path to a `.gguf` model file):

```bash
LLAMA_CPP_LIB=/path/to/llama/bin LLAMA_CPP_MODEL=/path/to/model.gguf blazium --headless --path . -s run_tests.gd
```
