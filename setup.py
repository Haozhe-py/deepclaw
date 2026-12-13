"""Build and installation configuration for the DeepClaw distribution.

The distribution is published as ``deepclaw-agent`` because the name
``deepclaw`` is already used by an unrelated project on PyPI. The import
package remains ``deepclaw``, so application code is unaffected.

Build locally with ``python -m build`` and upload with ``twine upload``.
"""

from __future__ import annotations

import re
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"
PACKAGE_INIT = ROOT / "src" / "deepclaw" / "__init__.py"


def _read_version() -> str:
    """Return the version declared in the package ``__init__`` file.

    Keeping a single source of truth avoids a release where the wheel version
    and ``deepclaw.__version__`` disagree.
    """
    text = PACKAGE_INIT.read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError(
            "Unable to find a __version__ assignment in "
            f"{PACKAGE_INIT.relative_to(ROOT)}."
        )
    return match.group(1)


LONG_DESCRIPTION = (
    README.read_text(encoding="utf-8")
    if README.is_file()
    else "A long-context agent built around a tree-shaped context manager."
)

setup(
    name="deepclaw-agent",
    version=_read_version(),
    description=(
        "A long-context agent built around a tree-shaped context manager."
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="Haozhe Xu",
    maintainer="Haozhe Xu",
    url="https://github.com/Haozhe-py/deepclaw/",
    license="MIT",
    license_files=("LICENSE",),
    keywords=[
        "agent",
        "llm",
        "long-context",
        "context-management",
        "retrieval",
        "deepseek",
        "openai",
    ],
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=["openai>=3.66.0"],
    extras_require={
        "dev": [
            "build>=1.0.0",
            "twine>=5.0.0",
            "pytest>=8.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15"
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    zip_safe=False,
)
