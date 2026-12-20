# Private Kaggle GPU runner

This helper uses Kaggle's own Python client. It requests a standard T4 session, sets private visibility and leaves Internet disabled by default. It does not configure billing, buy GPU time, attach external data or retry a run. Check your free balance in Kaggle before starting. The API cannot guarantee an allocation or reserve free hours. The default timeout is one hour.

Use Python 3.12. Run these commands from this directory. Replace the example script path with a reviewed standalone Python script or notebook. Relative imports and nearby files are unavailable to Kaggle. The job should check CUDA availability, log the actual GPU name and write outputs under `/kaggle/working`. Package the results in a single archive for easier retrieval.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest -v test_launch.py
.venv/bin/python launch.py prepare ../study.py exampleowner ./offline-preview
```

Preparation is offline. Inspect the two files in the newly created destination. Only code and metadata are staged. Notebook outputs and custom metadata are removed. A basic secret filter is included, but review the source yourself. Never add keys, account information or proprietary data to your script. A fresh slug is generated per invocation.

Generate a token at <https://www.kaggle.com/settings/api>. Store `KAGGLE_API_TOKEN` in the environment or a private dotenv file outside the repository. Add `--env-file /path/to/private.env` **before** the subcommand when using a file. The helper also accepts the legacy pair `KAGGLE_USERNAME` and `KAGGLE_KEY`. It isolates its configuration from other saved Kaggle logins.

```bash
.venv/bin/python launch.py whoami
.venv/bin/python launch.py push ../study.py --seconds 3600
# Replace OWNER/SLUG/1 with the exact reference printed by push
.venv/bin/python launch.py status OWNER/SLUG/1
.venv/bin/python launch.py output OWNER/SLUG/1 ./new-results
```

Only `push` launches a run. Add `--internet` to `prepare` or `push` only if a job must download verified public assets. A T4 session can expose two GPUs. Single-device code uses just one. Record the actual runtime and device reported by the job. A successful upload alone does not demonstrate GPU use.

If the token fails, check expiration and [account settings](https://www.kaggle.com/settings). If the accelerator is unavailable, check verification, active sessions and the remaining free quota under Notebook settings. Follow any phone verification prompt on Kaggle yourself. If a submission response is lost, check **My Code** before retrying to avoid duplicate jobs. For completed or failed runs, download outputs into a fresh directory. Treat logs as private.
