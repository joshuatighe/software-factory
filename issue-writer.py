"""
issue_writer.py - the Issue Writer agent for our software factory

This agent takes the feature request (the prompt from the human) and splits
it up into smaller issues that the worker can do one by one.

It can look at the repo with list_files and read_file so the issues point
at real files, but it can't change anything. It also doesn't touch GitHub,
the factory notebook takes the list this returns and makes the issues there.

To test it on its own:
    python issue_writer.py --target ./my-app --prompt "Add a dark mode toggle"

In the notebook:
    from issue_writer import run_issue_writer
    issues = run_issue_writer(prompt, target="./my-app")
"""

import argparse
import json
import sys
from pathlib import Path

from ollama import chat

MODEL = "qwen3"

# folders we don't want the agent looking through (way too big or not useful)
SKIP_DIRS = {".git", "node_modules", "dist", "build", ".next", "__pycache__", ".venv"}

# limits so we don't overload qwen3's context on a big repo
MAX_FILES_LISTED = 300
MAX_FILE_CHARS = 8000

# the format we want the final answer in
# we pass this to ollama with format= so the model has to follow it
ISSUE_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "acceptance_criteria": {"type": "array", "items": {"type": "string"}},
                    "files_likely_affected": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "title", "description",
                             "acceptance_criteria", "files_likely_affected"],
            },
        }
    },
    "required": ["issues"],
}

SYSTEM_PROMPT = """
You are the Issue Writer agent in a software factory.

Your job: turn a feature request into a short list of GitHub issues that a
coding agent will implement ONE AT A TIME, in order.

Rules:
- First use list_files and read_file to understand the codebase. Read only what you need.
- Do NOT modify any files. You are read-only.
- Each issue must be small: something one developer could finish in one sitting,
  touching only a few files.
- Order issues so earlier ones do not depend on later ones.
- Do not invent work the request did not ask for (no extra refactors, no tests
  unless asked).
- files_likely_affected must be real paths from list_files, or new files you
  expect to be created.
- acceptance_criteria are concrete, checkable statements ("Clicking the toggle
  switches the page background to dark").
- Usually 1-5 issues. A tiny request can be a single issue.
"""


# ---------------- tools ----------------
# these are built inside a function so they're locked to whatever repo
# folder we pass in (the original agent used a global ROOT for this)
def make_tools(root: Path):

    # note: ollama sends the docstrings below to the model as the tool
    # descriptions, so they need to stay clear
    def list_files() -> list:
        """List the files in the repository (skips .git, node_modules, build output)."""
        files = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                files.append(str(p.relative_to(root)))
                if len(files) >= MAX_FILES_LISTED:
                    files.append("... (list truncated)")
                    break
        return files

    def read_file(path: str) -> str:
        """Read a text file from the repository.

        Args:
            path: path relative to the repository root
        """
        target = (root / path).resolve()
        # don't let it read anything outside the repo
        if not target.is_relative_to(root):
            return "Error: access outside workspace is not allowed"
        if not target.is_file():
            return f"Error: {path} does not exist"
        try:
            text = target.read_text()
        except UnicodeDecodeError:
            return f"Error: {path} is not a text file"
        # cut off really long files
        if len(text) > MAX_FILE_CHARS:
            text = text[:MAX_FILE_CHARS] + "\n... (file truncated)"
        return text

    return {"list_files": list_files, "read_file": read_file}


# ---------------- agent ----------------
def run_issue_writer(prompt: str, target: str = "./", max_steps: int = 10,
                     model: str = MODEL, verbose: bool = True) -> list:
    """Runs the issue writer on a repo and returns the issues as a list of dicts."""

    def log(msg):
        if verbose:
            print(msg)

    root = Path(target).resolve()
    if not root.is_dir():
        raise ValueError(f"Target is not a directory: {root}")

    available = make_tools(root)
    tools = list(available.values())

    # conversation history, everything gets added to this as we go
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Feature request:\n{prompt}"},
    ]

    log("[Agent: IssueWriter] Starting")
    log(f"[Agent: IssueWriter] Request: {prompt}")

    # part 1: let it look around the repo with the tools
    for step in range(1, max_steps + 1):
        log(f"\n--- IssueWriter loop {step} ---")
        log("[Harness] Sending messages to model...")
        response = chat(model=model, messages=messages, tools=tools)
        messages.append(response.message)

        # no tool calls means it's done looking
        if not response.message.tool_calls:
            log("[Harness] Agent finished exploring.")
            break

        for call in response.message.tool_calls:
            name = call.function.name
            args = call.function.arguments or {}
            log(f"  [Tool] {name}({args})")
            # if the model calls a tool wrong we send the error back to it
            # instead of crashing (the original version would just crash here)
            try:
                result = available[name](**args) if name in available else f"Unknown tool: {name}"
            except Exception as e:
                result = f"Error: {e}"
            log(f"  [Result] {str(result)[:200]}")
            messages.append({"role": "tool", "tool_name": name, "content": str(result)})
    else:
        log(f"[Harness] Reached max_steps ({max_steps}); moving on to writing issues.")

    # part 2: ask for the actual issues, no tools this time,
    # and format= makes it stick to our schema
    messages.append({
        "role": "user",
        "content": "Now output the issues as JSON matching the required schema. Output only JSON.",
    })
    log("\n[Harness] Requesting final structured issue list...")

    # gets 2 tries in case the JSON comes back broken
    issues = None
    for attempt in range(1, 3):
        response = chat(model=model, messages=messages, format=ISSUE_SCHEMA)
        try:
            issues = json.loads(response.message.content)["issues"]
            break
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log(f"[Harness] Invalid JSON on attempt {attempt}: {e}")
            messages.append(response.message)
            messages.append({"role": "user", "content": "That was not valid JSON for the schema. Try again."})

    if not issues:
        raise RuntimeError("Issue writer did not produce a valid issue list.")

    # the model doesn't always number things right so we just redo the ids
    for i, issue in enumerate(issues, start=1):
        issue["id"] = i

    log(f"[Agent: IssueWriter] Produced {len(issues)} issue(s):")
    for issue in issues:
        log(f"  #{issue['id']} {issue['title']}  ->  {issue['files_likely_affected']}")
    return issues


# ---------------- run from terminal ----------------
# only runs when you do `python issue_writer.py ...`, not when the notebook imports it
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Break a feature request into issues.")
    parser.add_argument("--prompt", required=True, help="the feature request")
    parser.add_argument("--target", default="./", help="repo to read (default: current directory)")
    parser.add_argument("--max-steps", type=int, default=10, help="max exploration loops (default: 10)")
    parser.add_argument("--model", default=MODEL, help=f"ollama model (default: {MODEL})")
    parser.add_argument("--out", help="also save the issues to this JSON file")
    args = parser.parse_args()

    try:
        result = run_issue_writer(args.prompt, args.target, args.max_steps, args.model)
    except Exception as e:
        sys.exit(f"[Harness] Issue writer failed: {e}")

    print("\n" + json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"[Harness] Saved to {args.out}")