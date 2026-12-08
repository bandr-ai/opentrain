---
description: Post-trains models for whatever the user wants, within the Trainfile's budget and gate. The one agent you talk to.
mode: primary
color: green
steps: 200
permissions:
  "*": allow
  "read .opentrain/heldout/**": deny
  "read .opentrain/opentrain.db": deny
  "heldout.read": deny
  "job_wait": deny
---
