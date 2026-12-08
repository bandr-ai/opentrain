---
name: excalidraw-diagram
description: The user's hand-drawn Excalidraw-style pages for coding runs, plans, data flow and results. Use for run artifacts and when they ask for their usual sketch or diagram style.
tools: train
---

# Excalidraw-style pages in OpenTrain

Make the work visible in the chat's tabs, in the user's hand-drawn diagram style. This is the
OpenTrain version of the personal Claude `excalidraw-diagram` skill; it works with every provider.
Read `artifact/design` for the page schema and evidence rules.

Use OpenTrain's `artifact_make`, `data_card` and `plan_set` tools. The app's native sketch renderer
provides rough outlines, hand-drawn headings and flat pastel fills in light and dark mode. Prefer
native blocks over custom HTML: diagrams in `flow`, counts in `funnel`, comparisons in `bars` or
`chart`. Each visual answers one question, with short labels and a consistent color per kind of
thing. Never use stripes or hatching. Keep arrows and labels clear of boxes.

Do not paste the Claude HTML template into an OpenTrain page: artifact HTML is static and sanitised,
so external rough.js scripts and click handlers will not run there. Use native page navigation,
details and the Plan view for explanations and interactions. The application's renderer owns fonts
and drawing libraries; tools supply the content.

Create a short Live overview early, before a long import or mining job: what the user wants, the
next stages, what is running and what is still unknown. Update the same page as facts arrive. Do
not wait for task mining or training estimates to show an overview; label unknown counts as unknown.
An overview is not spending approval. Use `plan_set` for the actual approval plan when the run's
settings and estimates are ready; never substitute an outline artifact for that plan.

After importing, publish `data_card` with real counts. Keep Data, Metrics and Runs evidence in their
respective tabs. No invented measurements, no sealed task content, and no implied approval from a
page's existence. All long or paid actions retain the normal plan and permission checks.
