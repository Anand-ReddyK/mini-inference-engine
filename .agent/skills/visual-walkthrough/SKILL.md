---
name: visual-walkthrough
description: >-
  Walk through code step by step using consistent data-state names and interactive
  HTML visuals. Use when the user asks to explain, visualize, or build intuition
  for files or functions one step at a time without jargon or text dumps.
---

# Visual Code Walkthrough (`visual-walkthrough`)

Guide the user through unfamiliar code **one step at a time** as a two-way conversation, pairing short plain-language explanations with interactive HTML visuals and a consistent **state map**.

## 1. Read first & plan the state map

Read the target file(s) before teaching anything. Break the code into an ordered sequence of small **steps**:
- Treat one small function—or one logical phase of a larger function—as one **step**.
- Define a memorable **state map** of the data at each stage (e.g., `Token IDs` → `Token Grid` → `Balanced Grid` → `Next-Word Scores`). Introduce each state name as the walkthrough reaches it and reuse the exact same name in both prose and visuals across every file.
- Pick a tiny, concrete **toy input** (e.g., 3 tokens × 4 numbers) so the user can trace real numbers by eye.

**Done when:** You have the step sequence, consistent state names, and a toy input ready.

## 2. Choose how to deliver visuals (environment branch)

Check what rendering capabilities your current environment has:

- **Inline chat visuals available** (e.g., your environment has an inline HTML/UI widget skill or artifact embed tool):
  Load and follow that visual skill to render **one focused interactive HTML visual per step** (inline when a single compact panel fits cleanly, or as a standalone side-pane artifact when multiple stacked panels need full breathing room).
- **Terminal or text-only chat** (no inline HTML rendering in chat):
  Write **self-contained HTML documents** on disk (e.g., inside a dedicated `visuals/` or scratch folder) that the user can open in a browser beside the terminal:
  - Default to **one HTML document per code file** being explained, appending or revealing a new step section/tab as the conversation reaches each step.
  - Use judgment on granularity: split into a new document when a single file's page becomes cluttered or heavy, rather than producing either one giant monolithic file or dozens of tiny single-step files.
  - After updating the document, tell the user the file path and which step/tab to view.

## 3. Run one step at a time (strict gate)

For the current **step** only:

1. **Name the transition:** State `Input State` → `Output State` and link the exact file/lines being explained.
2. **Explain why before what:** Start with the problem this step solves in plain everyday words (volume leveling, position clocks, hiding future words), then walk through the key lines using the toy input.
3. **Create the step visual:** Build an interactive HTML visual (following Section 4) showing the transformation in motion.
4. **Pause at the gate:** Stop after **one step** and ask if the picture clicks or if they want to go to the next step.
   - If the user asks a clarifying question (e.g., *"what does `outer` do?"* or *"why slice here?"*), answer that question directly with a focused micro-visual before advancing to the next step.

**Done when:** The user confirms understanding or asks to move on.

## 4. Visual design rules (portable HTML)

Keep every visual self-contained and effortless to read in any browser or chat frame:

- **Motion over static boxes:** Include interactive controls (step beats, a slider, a toggle, or Play/Pause) with smooth CSS/SVG transitions so the user watches shapes split, rotate, mask, or blend.
- **Zero-assumption portability:** Write plain HTML + inline CSS + inline JS (only use external helpers when your environment explicitly provides and allowlists them). Support both light and dark appearances cleanly (`prefers-color-scheme` or host theme variables when present).
- **Exact toy math:** Compute numbers honestly from the toy input in JS or verify them first, and label toy examples clearly as illustrative.
- **Spacious vertical stacking & legibility:** Keep text ≥ 12px, avoid crowded tables or cramming multiple boxes side-by-side into narrow columns. Stack distinct panels vertically (above and below) with generous sizing so charts, axis labels, and numbers stay roomy and readable; whenever stacked panels exceed inline height limits, deliver as a standalone side-pane HTML artifact instead of shrinking or clipping content.

## 5. Wrap up

When the final step of the requested file(s) finishes, include a recap view of the complete **state map** from entry to output so the user retains one connected mental model of the whole codebase.
