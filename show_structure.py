"""
show_structure.py
Run this script from anywhere to print the Q-PIGEON project directory tree.
Usage: python show_structure.py [root_dir]
"""

import os
import sys

# Files/dirs to exclude from the tree
EXCLUDE = {
    "__pycache__", ".git", ".idea", ".vscode",
    "*.pyc", "*.pyo", "*.egg-info", ".DS_Store",
}


def should_exclude(name: str) -> bool:
    if name in EXCLUDE:
        return True
    for pattern in EXCLUDE:
        if pattern.startswith("*") and name.endswith(pattern[1:]):
            return True
    return False


def print_tree(root: str, prefix: str = "", max_depth: int = 4, depth: int = 0) -> None:
    if depth > max_depth:
        return

    try:
        entries = sorted(os.listdir(root))
    except PermissionError:
        return

    entries = [e for e in entries if not should_exclude(e)]

    for i, entry in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "
        path = os.path.join(root, entry)

        if os.path.isdir(path):
            print(f"{prefix}{connector}{entry}/")
            extension = "    " if is_last else "│   "
            print_tree(path, prefix + extension, max_depth, depth + 1)
        else:
            size = os.path.getsize(path)
            size_str = f"{size:,} B" if size < 1024 else f"{size/1024:.1f} KB"
            print(f"{prefix}{connector}{entry}  ({size_str})")


def collect_tree(root: str, prefix: str = "", max_depth: int = 4, depth: int = 0) -> list:
    """Same as print_tree but returns lines instead of printing."""
    lines = []
    if depth > max_depth:
        return lines
    try:
        entries = sorted(os.listdir(root))
    except PermissionError:
        return lines

    entries = [e for e in entries if not should_exclude(e)]

    for i, entry in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "
        path = os.path.join(root, entry)

        if os.path.isdir(path):
            lines.append(f"{prefix}{connector}{entry}/")
            extension = "    " if is_last else "│   "
            lines.extend(collect_tree(path, prefix + extension, max_depth, depth + 1))
        else:
            size = os.path.getsize(path)
            size_str = f"{size:,} B" if size < 1024 else f"{size/1024:.1f} KB"
            lines.append(f"{prefix}{connector}{entry}  ({size_str})")
    return lines


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    abs_root = os.path.abspath(root)
    root_name = os.path.basename(abs_root)

    header = f"Project structure: {abs_root}\n"
    lines = [root_name + "/"] + collect_tree(root)

    # Print to console
    print(f"\n{header}")
    for line in lines:
        print(line)
    print()

    # Save to txt file next to this script
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "structure.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write("\n".join(lines) + "\n")

    print(f"[Saved to {out_path}]")


if __name__ == "__main__":
    main()