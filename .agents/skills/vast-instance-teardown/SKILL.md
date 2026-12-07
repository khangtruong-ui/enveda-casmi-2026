---
name: vast-instance-teardown
description: >-
  Destroys the current Vast.ai instance reliably at the end of a research session,
  with a watchdog that re-issues destroy if the first attempt has no effect. Use
  when work is finished, pushed, and the user asked to kill/destroy/stop the instance.
---

# Vast.ai Instance Teardown (with retry watchdog)

`sleep N && vastai destroy instance ...` **sometimes has no effect**: the command dies with the
agent session, or the API call fails transiently and the instance keeps running and billing.
Always use the watchdog below, never a bare one-shot destroy.

## Pre-flight (nothing on the instance survives destroy)
1. Commit + push all work, open the PR, and confirm `git status` is clean and the branch is on the remote.
2. Note anything else you need (logs, results) — `/workspace` is not a volume unless
   `vast-capabilities | jq .instance.workspace_is_volume` is `true`.

## Destroy
```bash
bash .agents/skills/vast-instance-teardown/scripts/destroy_instance.sh 60 60 30
#   grace=60s before the first destroy (lets the agent finish its final message)
#   then every 60s: re-check status and re-issue destroy immediately (no sleep) while still alive
#   stops after 2 consecutive 'gone' readings or 30 tries; log: /tmp/vast_teardown.log
```
Manual equivalent (uses the Vast-injected credentials, CLI is not pre-authenticated):
```bash
vastai show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw | jq .actual_status
vastai destroy instance $CONTAINER_ID --api-key $CONTAINER_API_KEY     # no confirmation prompt
```
If, after a timer, the instance still shows `running`, run the destroy again **directly, without sleeping**.

## Notes
- `destroy` deletes the instance and its disk (stops all billing). `stop` only halts GPU billing; storage is still billed. Use `stop` only if the user explicitly asks to keep the disk.
- Kaggle instances use a different procedure (`kaggle-ssh-blocker --stop`, see AGENTS.md §6.5).
