---
name: learn
description: >-
  Project-guided learning workflow. Use to bootstrap a new learning project via
  a discovery interview, plan a Milestone into single-session chunks inside
  study/, continue the next Session in a code-along workflow, or wrap up a
  Session/Milestone with study notes and interview Q&As.
---

# Guided Project Learning (`learn`)

Guide a hands-on learning project across **Milestones** (`plan.md`) broken into single-sitting **Sessions** (`study/`), adapting to the project's own goals, methodology, and evolving history.

## 1. Check project state

Check the project root for `TEACHING_GUIDE.md`, `plan.md`, `study/`, and existing source files.

- **If `TEACHING_GUIDE.md` or `plan.md` is missing:** Run **Section 2 (Bootstrap)** first.
- **If both exist:** Read `TEACHING_GUIDE.md`, `plan.md`, and all existing `study/` files to recover the project's goal, scope boundaries, strict teaching/collaboration rules, prior implementations, and any updated learning objectives, then proceed to **Section 3 (Plan Milestone)** or **Section 4 (Run Session)**. Treat `TEACHING_GUIDE.md` as binding for every session.

**Done when:** You know whether the project needs bootstrapping, a new Milestone Session Plan, or the next unchecked Session.

## 2. Bootstrap a new learning project (when docs are missing)

Interview the user one question at a time (using `ask_question` with a recommended option) to resolve:

1. **Learning goal & deliverable:** What they want to build and master.
2. **Scope & depth:** Which topics belong in scope, up to which target milestone, and what each option adds to their skills or portfolio.
3. **Learning methodology:** How they prefer to code along, organize files, verify progress, and record notes.

After alignment, create:
- `TEACHING_GUIDE.md` — overarching goal, scope filter (what to emphasize vs. skip), collaboration rules, and study-note format.
- `plan.md` — high-level list of **Milestones** (`Milestone 1`, `Milestone 2`, ...), keeping session-level detail and arbitrary milestone-numbered source filenames out of `plan.md`.

**Done when:** Both `TEACHING_GUIDE.md` and `plan.md` exist and the user confirms the roadmap.

## 3. Plan a Milestone into Sessions (when starting a Milestone)

When starting a Milestone from `plan.md` that has no `study/` file yet, create `study/mNN_<topic>.md` (matching the Milestone number and name). Before writing its breakdown:

- Review earlier `study/` files and existing code to see what primitives already exist, what trade-offs were chosen, and whether any learning objective shifted since `plan.md` was written.
- Divide the Milestone into concrete **Sessions** (`Session 1`, `Session 2`, ...), each scoped to finish comfortably in one sitting with a runnable verification check.
- Design clean, idiomatic files and subfolders organized by responsibility (using descriptive domain names rather than stuffing an entire milestone into one file or using milestone numbers like `mNN_`, `m2_`, `M3` in source filenames, identifiers, or comments), while keeping earlier baselines runnable.

Start `study/mNN_<topic>.md` with a **`## Session Plan`** checklist (`- [ ] Session 1: ...`) containing more implementation detail than `plan.md` (target modules/subfolders, key concepts, runnable check, and any adjustments carried over from prior milestones).

**Done when:** `study/mNN_<topic>.md` exists with a clear `## Session Plan` and the user agrees to start Session 1 (or proceed directly into Session 1 if they asked to start the Milestone).

## 4. Run one Session

Execute the next unchecked **Session** in `study/mNN_<topic>.md`, strictly following `TEACHING_GUIDE.md`:

- **Explain before coding:** Cover the problem, underlying mechanics, tensor shapes/layouts, and design rationale before sharing any code.
- **Code along in chat (user-authored):** Present implementation pieces in chat one chunk at a time, naming the target file/subfolder for each piece, and explain why non-obvious lines exist. Let the user write/paste the code into their source files and ask questions before moving on—only write or edit project source files directly when the user explicitly asks you to apply them (limit proactive file edits to docs, plans, and `study/` notes).
- **Verify on real outputs:** Once the user has written the code, run the session's deliverable or check on real inputs/hardware and inspect concrete metrics/behavior before closing the Session.

**Done when:** The user has coded along, the Session's runnable check passes, and the user confirms understanding.

## 5. Update study notes and interview Q&As

Route notes into `study/` strictly by scope:

1. **Milestone-only notes (`study/mNN_<topic>.md`):** At the end of each Session (and Milestone), update only milestone-specific records here:
   - Check off the completed Session (`- [x]`) in `## Session Plan` and record any scope adjustments or carryover notes for future milestones.
   - Append **Session Notes & Verified Outputs** (what was built, why key choices were made, measured results).
   - Append **Project Walkthrough Q&As** (how to explain and defend this milestone's design and numbers to an interviewer).
   - Append **Domain Interview Q&As** (technical interview questions and strong answers grounded in the milestone's implementation).
2. **General fundamentals & tool reference (`study/<topic>_qa.md`):** Place cross-milestone, foundational explanations—general LLM architecture/mechanics, PyTorch tensor/API behavior, hardware/CUDA concepts, and conceptual doubts raised during sessions or walkthroughs—into dedicated evergreen Q&A files (e.g., `study/llm_fundamentals_and_pytorch_qa.md`) rather than mixing them into milestone files. If any general Q&A file grows too large, split it into separate topic-specific files inside `study/` (one topic per file).

**Done when:** `study/mNN_<topic>.md` holds updated milestone progress/notes/Q&As, any general concepts are captured in the appropriate `study/<topic>_qa.md` file, and the next Session or Milestone is queued cleanly.
