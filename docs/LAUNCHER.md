# Launcher and detached-host lifecycle

How `airmesh.py` starts, restarts, stops, and recovers from crashed
launches. The user-facing summary lives in
[docs/README.md](README.md#troubleshooting); this page is the full
procedure for operators.

## Restarting from the UI

After editing backend Python files, the header shows **"restart
needed"** and the **Restart server** button highlights. Clicking it
posts `/api/restart`; the server refuses while mesh/sweep work is in
progress, otherwise drains admission, lets uvicorn close the socket,
and `os.execv`s the same interpreter/command so every module is
imported fresh. The page polls `/api/health` until the new process's
`boot` id appears and then reloads itself — no closing the terminal or
browser is needed. `--reload` mode and bare uvicorn hosts cannot
self-restart and return a clear 503; foreground Ctrl-C and detached
`--stop` still work.

Opening the app again while its detached host is running stale code
does the same one-click update **in place**: the launcher
authenticates to the old host and posts `/api/restart` (with the
local-only restart header) instead of shutting it down and spawning
another interpreter. uvicorn closes the socket and `os.execv`s the
same process, the existing credential record stays byte-for-byte
valid, and the launcher reopens the page as soon as the fresh `boot`
id answers — no multi-second stop/absence wait and no second server
startup. The header chip also shows **restart needed** on its own.

## If a worker start is unresolved

If a thread cannot be started (or any exception escapes at the
thread-launch boundary), the request returns HTTP **503** with
`... start ambiguous`. An ambiguous launch is never rolled back.
**A 503 alone is not the recovery trigger**: the dispatched worker may
still be running and may settle before or after the response arrives.
The trigger is the job's CURRENT marker — `/api/jobs/{id}` still shows
`"start_unresolved": true`, whatever the reported `status` is. While
the marker is set, new mesh/sweep requests are refused (the error
names the blocking job id) and the authenticated shutdown endpoint
refuses. When the job settles, completion clears the marker and
everything resumes.

If `/api/jobs/{id}` keeps showing `"start_unresolved": true`,
recovery is an **operator-directed termination** of the server, not a
coordinated shutdown:

1. Recheck the marker itself (`GET /api/jobs/{id}`): only
   `"start_unresolved": true` being FALSE or absent means resolved. Do
   NOT infer resolution from `status` — the snapshot can report
   `"status": "error"` together with `"start_unresolved": true` while
   the worker is still finalizing (the marker clears at worker
   completion, not when a terminal status is recorded).
2. **Foreground instance:** stop it where you started it — press
   Ctrl-C in that terminal or close the console window. Any live work
   is interrupted.
3. **Detached instance:** the authenticated stop refuses while the job
   is unresolved (by design). To end the server from the operating
   system you must first establish the process identity independently:
   - read the recorded pid in `runs/airmesh.pid` (and, if your
     launcher records instance files under `runs/instances/`, match
     the recorded `pid` / `token` fingerprint there too);
   - confirm that pid's **command line** is this `airmesh.py` with
     `--foreground` and the expected `--host`/`--port` — on Windows,
     e.g.
     `powershell -Command "Get-CimInstance Win32_Process -Filter 'ProcessId=<pid>' | Select-Object -ExpandProperty CommandLine"`;
   - confirm the same pid owns the listening port, e.g.
     `Get-NetTCPConnection -LocalPort 8090 -State Listen | Select-Object OwningProcess`;
   - a stale pid can be reused by another Python process, and a pid or
     image name alone does not prove launch identity. If the command
     line and port do not match the server you launched, **do not kill
     that process** — find the server by its listening port instead;
   - only after the identity is confirmed, terminate the verified
     process (e.g. `taskkill /PID <pid> /T /F`, or Ctrl-C/close its
     console when it runs in the foreground).
   Note: the authenticated launcher's
   `airmesh.py --stop --host <h> --port <p>` verifies the live
   instance's identity (challenge-response over the per-launch token)
   and asks it to stop itself; it refuses while the job is unresolved.
   Neither `--stop` nor `--clear-pending-record` is a substitute for
   the identity checks above when a forced kill is actually required.
   `--stop` also refuses (exit code 1) when no launch record exists
   but the endpoint is not affirmatively absent — it never reports
   success for a listener it could not authenticate.
4. Expect any in-flight mesh or sweep to be interrupted and staged
   files on disk to be incomplete. Launch airmesh again (the unresolved
   job lived only in memory), then inspect the output folder for
   partial files before re-running.

## Stopping the detached host and orphaned launch records

```bash
python airmesh.py --stop --host 127.0.0.9 --port 8090   # authenticated stop
```

Each detached launch gets a per-endpoint launch record under
`runs/instances/` and a per-launch token delivered to the server
through the environment (`AIRMESH_INSTANCE_TOKEN`, never through the
command line). The serving process also holds an OS file lock on the
record's `.live` marker for its whole lifetime, so a crashed or
killed host is recognised on the next launch even when dead loopback
ports time out instead of refusing. `--stop` verifies the instance's
identity before asking it to shut down gracefully, clears the record
only when the instance is confirmably gone, and returns success (0)
only on confirmed stop or an affirmatively absent endpoint.

If a launcher crashed (or its child died before binding), an orphaned
**pending** launch record can block relaunch. Recover explicitly,
once you know nothing is serving that endpoint:

```bash
python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090
#   reports the record path and the exact command; leaves the record unchanged
python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090 --confirm
#   clears the record ONLY when its state is "pending" AND the endpoint is
#   affirmatively absent (connection refused); refused otherwise
```

A record whose state is `running` is never cleared this way — stop
that instance with `--stop` or follow the operator-directed
termination steps above.

## Port 1

Port **1** is deliberately not the default: Chromium refuses to
navigate to it (`ERR_UNSAFE_PORT`), so the UI would not load in a
browser even though the OS allows the bind.
