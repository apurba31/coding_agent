# Repository skills

Chat discovers repository-local skill files at these locations:

```text
.agents/skills/<skill-name>/SKILL.md
.github/skills/<skill-name>/SKILL.md
.claude/skills/<skill-name>/SKILL.md
```

Each file may start with YAML-style frontmatter. The name is optional; the
directory name is used when it is missing. A description is recommended because
the agent uses words in the task and description to choose up to three skills.

```markdown
---
name: test-workflow
description: Use when adding tests, running pytest, or debugging a failing test.
---

Run the smallest relevant test first. Include the command and result in your summary.
```

When a skill matches, chat prints its name and adds its instructions to the
request context. The loader reads only `SKILL.md`, ignores oversized or secret
files, and confines resolved paths to the selected repository. Skill text is
repository-provided workflow guidance; it cannot override the user's request or
the agent's safety rules.
