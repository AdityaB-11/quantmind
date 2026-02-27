"""
Sandboxed Python code executor for the Strategy Builder agent.

Runs generated strategy code in a subprocess with a timeout so a
buggy LLM-generated function can't hang the main process.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


_EXECUTOR_TIMEOUT = 30  # seconds


def run_code_in_sandbox(
    code: str,
    setup: str = "",
    timeout: int = _EXECUTOR_TIMEOUT,
) -> dict:
    """
    Execute Python code in a subprocess.

    Args:
        code: The strategy code to execute.
        setup: Optional prologue (imports, helpers).
        timeout: Seconds before killing the process.

    Returns:
        {"success": bool, "stdout": str, "stderr": str}
    """
    full_code = textwrap.dedent(f"""
import warnings
warnings.filterwarnings("ignore")
{setup}
{code}
""").strip()

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(full_code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout[-3000:],    # truncate to avoid huge output
            "stderr": result.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "stdout": "", "stderr": f"Execution timed out after {timeout}s"}
    except Exception as e:
        return {"success": False, "stdout": "", "stderr": str(e)}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def syntax_check(code: str) -> tuple[bool, str]:
    """Quick syntax check without execution."""
    try:
        compile(code, "<string>", "exec")
        return True, ""
    except SyntaxError as e:
        return False, str(e)
