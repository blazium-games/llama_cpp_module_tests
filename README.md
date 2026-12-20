# llama_cpp_module_tests

<p align="center"><img src=".github/readme/card.png" width="100%" alt="llama.cpp module tests for Blazium Engine"></p>

**llama.cpp:** Runs local language models in GGUF format through llama.cpp, with sessions and embeddings.

Main classes: `LlamaCpp`, `LlamaCppModel`, `LlamaCppSession`, `LlamaCppEmbeddings`.

## Watch it run

<a href="https://github.com/blazium-games/blazium-assets/blob/main/Marketing/Videos/modules/module-llama-cpp-walkthrough.mp4"><img src=".github/readme/results.png" width="100%" alt="The llama.cpp tests running on Blazium 0.9.83"></a>

Recorded on 2026-12-19 with the released Blazium 0.9.83 editor for Windows (Godot 4.8 line): **27 tests, 285 checks, none failing.** [Watch the walkthrough](https://github.com/blazium-games/blazium-assets/blob/main/Marketing/Videos/modules/module-llama-cpp-walkthrough.mp4) (28 s). It shows the test files, the code of one test and the real run, with nothing typed by hand.

Run the same tests yourself from this folder. The [Blazium CLI](https://blazium.app/download/cli) downloads the exact editor version and gives you its path, so you test on the same build as the recording:

```bash
blazium-cli install 0.9.83
"$(blazium-cli editors path 0.9.83)" --headless --path . -s run_tests.gd
```

In PowerShell:

```powershell
blazium-cli install 0.9.83
& (blazium-cli editors path 0.9.83) --headless --path . -s run_tests.gd
```

To try another build, install it by version number (`blazium-cli install <version>`) and pass that number to `editors path`. `blazium-cli editors` lists what you have installed.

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
