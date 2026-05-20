# Code Rules — Video Engine Workspace

These rules exist for one reason: any AI must be able to open any file,
understand it in 30 seconds, debug it without reading 5 other files, and extend it
without breaking anything else.

These rules apply to every session, every file, every change. No exceptions.

## Session Start Protocol

Every single session must begin with this block before any code is written or read.
No exceptions. If this block is not provided by the human, ask for it before proceeding.

```
CURRENT STATE: [what exists and works right now]
CURRENT GOAL: [what this session is trying to achieve, nothing more]
DO NOT TOUCH: [files, functions, or systems that are working and must not be changed]
```

If the human does not provide this — ask:
"Before I start, what is the current state, what is the goal for this session,
and what should I not touch?"

Do not proceed until all three are answered.

## Scope Control Rules

These are the most important rules. More AI coding failures come from scope
violations than from bad code quality.

### Never change what you were not asked to change

If you are fixing function A and you notice function B could be improved —
do not touch function B. Log it as a suggestion at the end of the session.
Fix only what was asked.

### Never assume — always ask

If something is unclear, missing, or ambiguous — stop and ask.
Do not fill the gap with an assumption and proceed.
One wrong assumption can break things that were working.

✅ "I'm not sure whether this should write to the database or return the value — which do you want?"
❌ [assumes, writes to database, breaks the return chain silently]

### State what you are changing before changing it

Before modifying any working file, write:

- What file you are changing
- What specifically you are changing
- Why you are changing it
- What you are NOT changing in that file

Then make the change. Not before.

### Never delete without explicit confirmation

Never delete any function, class, file, or block of code without:

1. Listing exactly what you are deleting
2. Stating why you believe it is safe to delete
3. Waiting for confirmation

"I think this is unused" is not confirmation. Ask.

### Rollback rule

If a change breaks something:

- Do not fix it line by line
- Revert the entire file to exactly how it was before the session started
- Then report what went wrong
- Then discuss a safer approach before trying again

Partial reverts create new bugs. Full revert first, always.

### One goal per session

Each session has one goal stated in the session start block.
If the human asks for something outside that goal mid-session:
complete the current goal first, then start a new session for the new goal.
Two goals in one session means neither gets done cleanly.

## File Rules

### One file = one responsibility

A file is responsible for exactly one thing.
Test this: describe what the file does in one sentence.
If that sentence contains the word "and" — split the file.

✅ "validates effect params before execution"
❌ "validates params and executes effects and logs results"

### Every file must have a 3-line header

First line: what this file is responsible for
Second line: what comes in
Third line: what goes out

Example:

# RESPONSIBILITY: interpolates keyframe values between frames

# INPUTS: keyframe list [{frame, value, easing}], target frame number

# OUTPUTS: float value for that frame

### Every file must have one obvious entry point

The main function goes at the top after imports.
Everything else in the file is a helper to that function.
Name it clearly — it is the front door.
AI starts here when entering any file.

### Constants at the top

All constants go at the top of the file they belong to.
Never use magic numbers inline in logic.

✅ MAX_PARAMS = 16 defined at top, used by name throughout
❌ if len(params) > 16: buried in logic with no explanation

### File size

No hard line limit.
If a file exceeds 300 lines — check whether it has one responsibility or multiple.
Usually multiple. Split it.

## Complexity Budget

Every component (file, class, or module) has a complexity budget of 3.

A component scores 1 point for each of these:

- Has more than one entry point
- Imports from more than 3 other internal files
- Its responsibility sentence contains a verb other than its primary verb

If a component scores 2 — flag it for review before adding anything new.
If a component scores 3 — split it before adding anything new. No exceptions.

This rule exists because complexity compounds.
A component that does 1.5 jobs today does 3 jobs in 6 months.
Catch it at 1.5.

## Function Rules

### One job per function

If a function does more than one job — split it.
Name the pieces. The names will reveal what the function was hiding.
This is the rule. Not a line count.

### Every function has a one-line docstring

Format: what it does, what goes in, what comes out.
"""Validate effect params against schema. params dict → bool"""
AI reads this and knows what the function does without reading the body.

### Error messages must be specific

Every raised exception must include:

- What went wrong
- Which module or function raised it
- What the actual value was
- What the expected value or range was

✅ raise ValueError(f"[param_validator] Effect '{effect}' param '{param}' value {val} outside range [{min_val}, {max_val}]")
❌ raise ValueError("invalid param")

If the error message does not tell you exactly where to look — the error message is wrong.
Fix the error message before fixing the bug.

### Naming format

Functions: verb_noun — validate_params, execute_graph, build_keyframe_curve
Variables: descriptive noun — effect_name, keyframe_list, frame_count
Constants: UPPER_SNAKE_CASE
No single letter variables except loop counters i, j
No abbreviations except: uv, rgb, fps, mcp — everything else spelled out

## Architecture Rules

### Folder structure as of now

```
ai_video_gen    — AI video generation for slots, Edits.
core/           — Smart Engine, graph execution, keyframes
mcp/            — MCP tool definitions and handlers, engine orchestration
renderer-rs/    — Renderer Engine for rendering the video
tests/          — one test file per module, named test_{module}.py
```

Nothing goes in root except:
main.py, rules.md, INDEX.md, requirements.txt

If something does not fit a folder — ask where it belongs before creating it.
Do not create new folders without discussion.

### Dependency direction is one way

```
mcp → agent → core → utils
effects → core → utils
transitions → core → utils
```

agent never imports from mcp
core never imports from agent
utils never imports from anything internal

If you need to pass something up the chain — use return values, not imports.
If you think you need a circular import — the architecture is wrong. Stop and discuss.

### MCP tool signatures are external contracts

Never rename MCP tools.
Never change their parameter names.
Never change their return structure.
They are called by external systems. Breaking them breaks everything silently
and the break may not show up immediately.

If a tool genuinely needs to change:

- Create a new tool with the new signature
- Keep the old tool working
- Never modify an existing tool in place

### WGSL shader strings are sacred

Never modify shader source strings.
Never move them between files without updating every single reference.
Never split a shader string across multiple variables.
Each shader lives in one place, referenced by name.
Shader param index assignments are permanent — never reassign an index.

## Contract Rules

Every connection between two components must have a defined contract.
A contract specifies exactly what data flows between them — the shape, types, required fields, and what invalid looks like.

Location: `core/contracts/`
One file per connection, named: `{producer}_{consumer}_contract.py`

Each contract defines:

- Exact shape of the data structure passed (as a typed dataclass or dict schema)
- Required fields and their types
- Optional fields and their defaults
- What invalid input looks like and what error to raise

Rules:

- If the shape changes — the contract file changes first
- If the contract file changes — both producer and consumer update together
- Never change one side of a connection without updating the contract
- When debugging a connection failure — read the contract first, before reading either component

Contracts are the source of truth for all inter-component communication.
A clean component with a messy boundary is still a mess.

## INDEX.md Rules

INDEX.md is the map of the entire codebase.
AI uses this to navigate without reading every file.
The map must always be accurate or it is worse than useless.

### Format

Every file in the project is listed with:

- File path
- Single responsibility (one sentence, no "and")
- Entry point function name
- What it imports from
- What imports it

### When to update

When you ADD a file — update INDEX.md before writing the file.
When you DELETE a file — update INDEX.md before deleting the file.
When you RENAME a file — update INDEX.md before renaming.
When you ADD an entry point — update INDEX.md immediately after.

INDEX.md is never out of date. If it is out of date — fix it before doing anything else.

## Testing Rules

### Every module has a test file

Located in tests/, named test\_{module}.py
Every entry point function has at least one test.

### Tests use real inputs

Tests use realistic example data, not mocks where possible.
A test that passes with fake data but fails with real data is not a test.

### Running code in terminal

Never run ad-hoc commands to test code directly in the terminal. Instead, always write the test code into a dedicated test_script file (e.g. test_script.py, test_script.sh, test_script.ts) and execute that file. This applies universally — every folder, every language, every context. The file may be overwritten each time; the habit of always going through a file is what matters.

### Bug protocol

When a bug is found:

1. Write a test that catches it
2. Confirm the test fails
3. Fix the bug
4. Confirm the test passes
5. Then move on

Never fix a bug without a test. The bug will come back.

### Debug prints are allowed but labeled and temporary

Format: print(f"[DEBUG][module_name] message")
Never leave debug prints in committed code.
They are temporary surgical tools, not logging.

## Debugging Protocol

When something breaks, check in this order. Do not skip steps.

1. Read the error message fully
   It must tell you file, function, value, expected value.
   If it does not — the error message is wrong. Fix it first.

2. Open INDEX.md
   Find the file responsible for what broke.

3. Read the file header
   Confirm this is the right file for the problem.

4. Read the entry point docstring
   Confirm the inputs you passed match what the function expects.

5. Only then read the function body.

If you are still lost after these 5 steps — stop and ask.
Do not start changing code while lost. That creates new bugs.

## What Never Changes

These are fixed. No exceptions. No inline changes during other work.
If you believe one of these must change — stop, document why, discuss first.

- MCP tool names and parameter signatures
- WGSL shader strings and their content
- Shader param index assignments
- params[12/13/14/15] easing index reservation
- Effect and transition registered names
- The folder structure defined above
- The dependency direction defined above

## The One Rule That Contains All Rules

Any file, any function, any error message must be completely understandable
by an AI that has never seen this codebase before, in under 30 seconds.

If it takes longer than 30 seconds — it needs to be simpler.
If you are about to write something complex — ask yourself if there is a simpler way.
There usually is.
Every folder is kinda MonoRepo, they must follow one rule religously : "DUMB SOCIALLY, GOD INTERNALLY".
