"""Prompts. Identical across arms except the compaction artifact (summary vs. project state).

The agent prompt is mini-swe-agent's default tool-calling prompt (config/mini.yaml) with the
NL2Repo-Bench task instruction (verbatim from openhands/openhands_app.py) and the full spec
(start.md) placed in the task message, so the spec is part of every request in every arm.
The step/time warnings follow mini-swe-agent's programbench.yaml.
"""

# Verbatim from NL2RepoBench openhands/openhands_app.py (pinned 781a1da).
NL2REPO_INSTRUCTION = (
    "According to the start.md in the workspace, implement the entire project as per the "
    "requirements specified in the document, ensuring that the final product can be directly run "
    "in the current directory. The running requirements should comply with the <API Usage Guide> "
    "section of the document. Please complete this task step by step."
)

SYSTEM_TEMPLATE = "You are a helpful assistant that can interact with a computer."

INSTANCE_TEMPLATE = """\
{{task}}

The workspace is /workspace (the current directory of every command). It contains start.md, \
whose full content is reproduced below between the START.MD markers.

<START.MD>
{{spec}}
</START.MD>

You can execute bash commands and edit files to implement the project. You do NOT have access \
to the internet. The project's dependencies are already installed in this environment.

## Recommended Workflow

This workflow should be done step-by-step so that you can iterate on your changes and any possible problems.

1. Read the requirements in start.md and plan the package layout
2. Implement the project files
3. Write small scripts or tests to check that the project works as start.md describes
4. Fix problems and check again
5. Submit your work by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
   Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>

## Command Execution Rules

You are operating in an environment where

1. You issue at least one command
2. The system executes the command(s) in a subshell
3. You see the result(s)
4. You write your next command(s)

Each response should include:

1. **Reasoning text** where you explain your analysis and plan
2. At least one tool call with your command

**CRITICAL REQUIREMENTS:**

- Your response SHOULD include reasoning text explaining what you're doing
- Your response MUST include AT LEAST ONE bash tool call
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files
- Submit your work and finish by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
  Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>

## Useful command examples

### Create a new file:

```bash
mkdir -p pkg && cat <<'EOF' > pkg/module.py
def hello():
    return "world"
EOF
```

### Edit files with sed:

```bash
# Replace all occurrences
sed -i 's/old_string/new_string/g' filename.py
```

### View file content:

```bash
# View specific lines with numbers
nl -ba filename.py | sed -n '10,20p'
```
"""

# Appended to every observation by the model's observation_template (same in every arm).
OBSERVATION_TEMPLATE = """\
{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, you can use a more selective search pattern.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}
{% if step_limit > 0 and step_limit - n_model_calls < 15 -%}

<IMPORTANT>
You are {{ step_limit - n_model_calls }} steps away from your step limit. After the limit your current \
workspace will be submitted as is. Stop debugging details: make sure the package imports and its main \
functions work, then submit with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
</IMPORTANT>
{%- endif %}
{% if wall_time_limit_seconds > 0 and wall_time_limit_seconds - elapsed_seconds < 600 -%}

<IMPORTANT>
About {{ ((wall_time_limit_seconds - elapsed_seconds) / 60) | int }} minutes remain before the time \
limit, after which your current workspace will be submitted as is. Wrap up and submit with \
`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
</IMPORTANT>
{%- endif %}
"""

FORMAT_ERROR_TEMPLATE = """\
{% if finish_reason is defined and (finish_reason == "length" or (finish_reason == "tool_calls" and not has_tool_calls)) -%}
Your previous response reached the output token limit (finish_reason={{ finish_reason }}) before you produced a tool call, so it was cut off. Respond more concisely and finish with exactly one bash tool call.
{%- else -%}
Tool call error:

<error>
{{error}}
</error>

Every response needs to use the 'bash' tool at least once to execute commands.
Call the bash tool with your command as the argument:
- Tool: bash
- Arguments: {"command": "your_command_here"}

If you have completed your assignment, submit with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
{%- endif %}
"""

# ---- Compaction artifacts -------------------------------------------------------------------

# Ablation A: a generic summary (no schema, no harness facts).
SUMMARY_REQUEST = """\
The conversation is about to be shortened to fit the context limit: the earlier turns will be \
replaced by your summary, and you will continue the task from it. Summarize the work so far so \
that you can continue from the summary alone. Be concise and specific. Reply with the summary \
only; do not call any tool."""

SUMMARY_HEADER = """\
[Earlier turns were removed to stay within the context limit. The task in the first message still \
applies in full. Your summary of the work so far follows.]

"""

# Treatment T: update a fixed-schema project state. Same call budget as the summary.
STATE_REQUEST = """\
The conversation is about to be shortened to fit the context limit: the earlier turns will be \
replaced by a structured PROJECT STATE that is kept for the rest of the task. Update the project \
state from the conversation so far.

Current project state (JSON; empty on the first update):
{state_json}

Reply with ONE JSON object only (no prose, no tool call), with exactly these keys:
{{
  "requirements": [{{"id": "R1", "text": "<one requirement from start.md, <= 20 words>",
                    "status": "todo|partial|done|verified", "evidence": "<file/function or test, <= 15 words>"}}],
  "decisions": ["<design decision that later work must stay consistent with, <= 25 words>"],
  "open_work": ["<concrete next step or known bug, <= 25 words>"]
}}

Rules:
- requirements: list every distinct public module, class, function, CLI or behaviour that start.md \
requires (at most {max_requirements}); keep ids stable across updates; "verified" only if a command \
in the conversation showed it working.
- Keep entries short. Do not restate start.md at length; it stays in the first message."""

STATE_HEADER = """\
[Earlier turns were removed to stay within the context limit. The task in the first message still \
applies in full. The PROJECT STATE below is maintained by the harness: fields marked (harness) are \
measured from the workspace; the rest are your own records from earlier turns.]

"""

# TS (exploratory): A's summary and T's state together, from the same two calls A and T make.
STATE_SUMMARY_HEADER = """\
[Earlier turns were removed to stay within the context limit. The task in the first message still \
applies in full. Below are your summary of the work so far and the PROJECT STATE maintained by the \
harness: fields marked (harness) are measured from the workspace; the rest are your own records from \
earlier turns.]

"""
