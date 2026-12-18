"""从仓库根目录运行 python -m demo.basics [01 02 ...]。"""

from pathlib import Path

from nhp.tools.notebooks import run

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    run(HERE, "基础算例")
