# Examples

| File | Needs an API key? | What it shows |
|---|---|---|
| `offline_demo.py` | No | A full run with a scripted model: policy denials, an approval, a budget, a JSONL trace, and an HTML report. Start here. |
| `file_assistant.py` | Yes | A file-editing agent over a workspace with a real policy and a cost cap, streaming to the terminal. |
| `ci_regression_test.py` | No (after recording once) | Turning a recorded cassette into a pytest regression test. |
| `policy.yaml` | | A realistic policy for a coding agent. |

Run the offline demo:

```bash
pip install -e .
python examples/offline_demo.py
open examples/out/demo.html      # or xdg-open / start
```
