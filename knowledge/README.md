# Carvaan help articles

Markdown files in this folder are what the agent's `rag_search` tool searches
(this README is ignored). Each `#` / `##` / `###` section becomes one chunk,
and the file name becomes the citation `doc_id` (e.g. `help_plan_trip.md` →
`help_plan_trip`).

Write them the way you'd answer a rider:

```markdown
# Planning a trip
Tap the + Plan Trip tab, choose your start and destination, ...

## Adding riders
...
```

Only put facts here that are true for the app. The agent cites these articles,
so wrong steps here become wrong answers.
