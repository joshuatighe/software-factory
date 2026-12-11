from pathlib import Path
import sys

from ollama import chat

def reviewer(issue, diff, log_file="./log.txt", target="./", max_steps=15):
    ROOT = Path(target).resolve()

    if not ROOT.is_dir():
        sys.exit(f"Target is not a directory: {ROOT}")

    def list_files():
        return [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file()
        ]

    def read_file(path):
        target = (ROOT / path).resolve()

        if not target.is_relative_to(ROOT):
            raise ValueError("Access outside workspace is not allowed")

        return target.read_text()

    def write_file(path, content):
        target = (ROOT / path).resolve()

        if not target.is_relative_to(ROOT):
            raise ValueError("Access outside workspace is not allowed")

        # LLMs sometimes pass literal '\n' escape sequences instead of real newlines
        content = content.replace("\\n", "\n").replace("\\t", "\t")
        target.write_text(content)
        return f"Updated {path}"


    # step 2: let the agent execute code
    import subprocess

    def run_python(path):
        target = (ROOT / path).resolve()

        if not target.is_relative_to(ROOT):
            raise ValueError("Access outside workspace is not allowed")

        try:
            result = subprocess.run(
                ["python", str(target)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10
            )

            return {
                "return_code": result.returncode,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:]
            }

        except subprocess.TimeoutExpired:
            return {
                "return_code": -1,
                "stdout": "",
                "stderr": "Execution timed out."
            }

    if log_file:
        class Tee:
            def __init__(self, *streams):
                self.streams = streams

            def write(self, data):
                for s in self.streams:
                    s.write(data)
                    s.flush()

            def flush(self):
                for s in self.streams:
                    s.flush()

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(sys.__stdout__, open(log_path, "w"))

    tools = [
        list_files,
        read_file,
        write_file,
        run_python
    ]

    messages = [
        { # system's instructions/restrictions to the agent
            "role": "system",
            "content": """
    You are a coding agent named reviewer.

    Work only inside the provided workspace.
    You will be provided with both a GitHub issue description and a git diff. analysis.
    The diff. analysis represents a worker agent's attempt to implement the GitHub issue.
    Please review the diff., issue and make changes if neccessary. Reasons for changes may be:
    Buggy code, poorly written code, poorly optimized code, or any other changes you see fit that are within the issue's scope
    """
        },
        { # user's unstructions to the agent
            "role": "user",
            "content": f"""
    Here is the GitHub issue:

    {issue}

    Here is the worker agent's diff:

    {diff}

    Review the diff against the issue and make any necessary changes.
    """
        }
    ] # end of messages

    available = {
        "list_files": list_files,
        "read_file": read_file,
        "write_file": write_file,
        "run_python": run_python
    }

    # this is my agent loop
    loop_count = 0

    while loop_count < max_steps:
        # printing current working step and status
        loop_count += 1
        print(f"\n--- Loop iteration {loop_count} ---")
        print("[Harness] Sending messages to model...")

        response = chat( # ollama method
            model="qwen3",
            messages=messages,
            tools=tools
        )

        messages.append(response.message)

        if not response.message.tool_calls:
            print(f"[Harness] No tool calls — agent finished after {loop_count} iteration(s).")
            print(response.message.content)
            break

        print(f"[Harness] Model requested {len(response.message.tool_calls)} tool call(s):")
        for call in response.message.tool_calls:
            function = call.function.name
            arguments = call.function.arguments
            print(f"  [Tool] {function}({arguments})")

            if function in available:
                result = available[function](**arguments)
            else:
                result = "Unknown tool"

            print(f"  [Result] {str(result)[:200]}")
            messages.append({
                "role": "tool",
                "tool_name": function,
                "content": str(result)
            })
    else:
        print(f"\n[Harness] Stopped: reached --max-steps limit ({max_steps}).")