$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
@'
from importlib.metadata import version
from pathlib import Path
import torch

packages = ['torch', 'transformers', 'accelerate', 'tokenizers', 'huggingface_hub', 'safetensors', 'gradio', 'numpy', 'pandas', 'scikit-learn', 'matplotlib']
lines = [f'{name}=={version(name)}' for name in packages]
dev = ['-r requirements.txt', f'pytest=={version("pytest")}', f'ruff=={version("ruff")}']
if torch.version.cuda:
    lines.insert(0, '--extra-index-url https://download.pytorch.org/whl/cu' + torch.version.cuda.replace('.', ''))
elif '+cpu' in version('torch'):
    lines.insert(0, '--extra-index-url https://download.pytorch.org/whl/cpu')
Path('requirements.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
Path('requirements-dev.txt').write_text('\n'.join(dev) + '\n', encoding='utf-8')
print('Dependency versions pinned successfully.')
'@ | python -
if ($LASTEXITCODE -ne 0) { throw 'Pinning failed. Verify the active environment and installed packages.' }
