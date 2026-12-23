# Rayyan_Thesis

MS thesis: "Gene Signature Development using a tool augmented agentic system" (ccRCC).

The project holds two pipelines. They are kept apart.

| Folder | What it is | Hugging Face repo (private) |
|---|---|---|
| `baseline_khan_sepsis/` | Reimplementation of Khan et al. (Bioinformatics 2025, btaf541) on the 609-gene sepsis set | `Hothead997/khan-baseline-609` |
| `ccrcc_signature/` | The new statistics-first ccRCC pipeline | to be created |
| `docs/` | Documents about the whole thesis | |
| `models/` | Model files (GGUF), shared by both pipelines. Never uploaded | |

## Rules

1. Each pipeline has its own Hugging Face repo. Neither repo holds the other's files.
2. Each run gets its own folder, `<pipeline>/runs/<YYYY-MM>_<model>_<scope>/`, with a `run_record.json`. Nothing is written to a shared runs folder.
3. Neither pipeline imports the other's code. Code reused from the baseline is copied into `ccrcc_signature/code/`, with a note of where it came from.
4. `data/` folders, `models/` and API keys (`.env`) are never uploaded. They are listed in `.gitignore`. Patient data is uploaded only after its data-use terms are checked.
5. Sepsis baseline results support no ccRCC claims.

## Shared model versions

| File | SHA256 |
|---|---|
| `models/Qwen3.8-27B-Q4_K_S.gguf` | `668942fa3f7cbe6692fed21663d6f3d272212b0c6a07e4bbdc8cecf22f4ca447` |

llama.cpp: `~/llama.cpp`, commit `81a22ceb7` (`b12860-6-g81a22ceb7`).
