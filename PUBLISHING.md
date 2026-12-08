# Publishing `pyfp4` to GitHub & PyPI

This guide walks you step-by-step through publishing **`pyfp4`** as your first open-source Python package (`pip install pyfp4`).

---

## Step 1: Push `pyfp4` to Its Own GitHub Repository

1. Create a new **empty** public repository on GitHub named `pyfp4` at:
   `https://github.com/udhaya30012004/pyfp4` *(do NOT check "Add a README" or "Add a license" — they are already in this folder)*.
2. Open PowerShell inside `E:\DMA\NV_FP4\pyfp4` and run:
   ```powershell
   cd E:\DMA\NV_FP4\pyfp4
   git init
   git status
   git add .
   git commit -m "Initial release of pyfp4 v0.1.0"
   git branch -M main
   git remote add origin https://github.com/udhaya30012004/pyfp4.git
   git push -u origin main
   ```

Once pushed, anyone can already install directly from GitHub:
```bash
pip install git+https://github.com/udhaya30012004/pyfp4.git
```

---

## Step 2: Build & Check the Distribution Files

From `E:\DMA\NV_FP4\pyfp4`:
```powershell
Remove-Item -Recurse -Force dist, build -ErrorAction SilentlyContinue
E:\DMA\NV_FP4\venv\Scripts\python.exe -m build
E:\DMA\NV_FP4\venv\Scripts\python.exe -m twine check dist\*
```
You should see `PASSED` for both `pyfp4-0.1.0-py3-none-any.whl` and `pyfp4-0.1.0.tar.gz`.

---

## Step 3: Practice Safely on TestPyPI (Recommended First!)

1. Create a free account at [https://test.pypi.org/account/register/](https://test.pypi.org/account/register/) and generate an **API token** under Account Settings → API tokens.
2. Upload to TestPyPI:
   ```powershell
   E:\DMA\NV_FP4\venv\Scripts\python.exe -m twine upload --repository testpypi dist\*
   ```
   - Username: `__token__`
   - Password: `<paste your pypi-... token>`
3. Inspect your page at `https://test.pypi.org/project/pyfp4/`.

---

## Step 4: Publish Live to PyPI (`pip install pyfp4`)

1. Create a free account at [https://pypi.org/account/register/](https://pypi.org/account/register/) (enable 2FA) and create an **API token**.
2. Upload to production PyPI:
   ```powershell
   E:\DMA\NV_FP4\venv\Scripts\python.exe -m twine upload dist\*
   ```
   - Username: `__token__`
   - Password: `<paste your pypi-... token>`
3. Within ~1 minute, `pip install pyfp4` will work worldwide!

---

## Step 5: Optional — Build & Run Docker Container

```bash
docker build -t pyfp4:0.1.0 .
docker run --gpus all -v ./out:/out pyfp4:0.1.0 quantize meta-llama/Llama-3.2-3B-Instruct -o /out
```
