# Results viewer: terminal and browser

Written 2026-11-18. How to look at runs without guessing which file to tail.

Every new experiment writes the same files (`runlib.py`):

```
runs/<name>/
  run.json        status, pid, phase, progress, command, git SHA, log paths
  metrics.jsonl   one row per aggregate number (config, split, metric, value, n, sem)
  items.jsonl     one row per query (gold rank, token accuracy, log-prob, agree_base)
  layers.jsonl    one row per edited layer (residual before/after, weight change, Eq. 22 scores)
  logs/main.log
```

`./exp` reads that layout. It uses only the standard library, so plain
`python3` works and no venv is needed.

---

## 1. Terminal (works now, over SSH)

```bash
cd ~/projects/DOME
./exp ls                       # all runs: ▶ running, ✓ done, ✗ failed, ☠ died (pid gone)
./exp tail mose_paper          # status header + recent log events (any unique part of the name)
./exp tail mose_paper -w       # same, refreshing every 15 s; Ctrl+C leaves, the run keeps going
./exp tail mose_paper -f       # follow the raw log
./exp show mose_paper          # results table, R@10 / objective / edit time per config and split
./exp show mose_paper -m R@10,tok_acc -s learn,retain
./exp layers mose_paper        # which layers each position edited, residual drop, |ΔW|/|W|
```

Older runs (before this layout) appear as `legacy`. `./exp import <run>`
translates their `results.json` into `metrics.jsonl` without changing anything
else. `lambda_sweep_round1` and `dome_mose_10rounds_lambda100` are already
imported.

Optional: put `alias exp=~/projects/DOME/exp` in `~/.bashrc`.

---

## 2. Browser, through the Tailscale host (one-time setup)

The VM (`192.168.2.202`) is not on Tailscale and stays that way. Your SSH
arrives from `192.168.2.200`, which is on your tailnet. The browser path is:

```
laptop/phone ──tailnet──▶ host 192.168.2.200 ──LAN──▶ VM 192.168.2.202:8080 (./exp serve)
```

### Step A. On the VM: keep `./exp serve` running

Quick, until the next reboot:

```bash
tmux new -d -s exp 'cd ~/projects/DOME && ./exp serve --port 8080'
```

Survives reboots (systemd user service):

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/exp-serve.service <<'EOF'
[Unit]
Description=DOME results viewer (./exp serve)

[Service]
WorkingDirectory=%h/projects/DOME
ExecStart=/usr/bin/python3 %h/projects/DOME/exp serve --port 8080 --host 0.0.0.0
Restart=on-failure

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now exp-serve
sudo loginctl enable-linger ubuntu      # keep user services running when you are logged out
```

Check from the VM: `curl -s localhost:8080 | head -3`. The VM firewall (`ufw`)
is inactive, so nothing else is needed on this side.

### Step B. On the host (192.168.2.200): make the VM reachable from the tailnet

`tailscale serve` cannot do this alone. Its reverse proxy only targets
`localhost`/`127.0.0.1` on the host itself (Tailscale docs, KB 1242). Two ways:

**Option 1 (recommended): advertise the VM as a one-address subnet route.**
No extra process, and it keeps working after reboots.

```bash
# on the host, if it is Linux: allow forwarding (once)
echo 'net.ipv4.ip_forward = 1' | sudo tee /etc/sysctl.d/99-tailscale.conf
sudo sysctl -p /etc/sysctl.d/99-tailscale.conf

# advertise only the VM, not the whole LAN
sudo tailscale set --advertise-routes=192.168.2.202/32
```

Then approve the route in the Tailscale admin console: Machines → the host →
Edit route settings → tick `192.168.2.202/32`.

On your laptop or phone, open **http://192.168.2.202:8080**. macOS, Windows,
iOS and Android accept routes automatically. A Linux laptop needs
`sudo tailscale set --accept-routes` once.

Undo: `sudo tailscale set --advertise-routes=` on the host.

This exposes every port on the VM to your tailnet devices, SSH included.
Nothing outside your tailnet can reach it.

**Option 2: only port 8080, via `tailscale serve` plus a local relay on the host.**

```bash
# on the host: relay localhost:18080 -> VM:8080 (keep running, e.g. in tmux or a systemd unit)
socat TCP-LISTEN:18080,bind=127.0.0.1,fork,reuseaddr TCP:192.168.2.202:8080
# publish it on the tailnet
sudo tailscale serve --bg --http=8080 localhost:18080
```

Then open `http://<host-tailscale-name>:8080`. Check with `tailscale serve status`
and undo with `tailscale serve reset`. Never use `tailscale funnel` here:
funnel makes the page public on the internet.

### What the page shows

- `/` lists every run with its status and progress, like `./exp ls`.
- `/run/<name>` shows the question, the command and SHA, a results table per
  metric with bars and ± SEM, and the last log events.
- Click any metric name to switch tables.

The page reloads every 30 s. It is read-only and has no login, so keep it on
the tailnet.

---

## For Claude: launching a run

1. Use `runlib.Run.start(...)` in the script. Log with `log()` to stdout and redirect it to
   `runs/<name>/logs/main.log`.
2. Launch with `nohup ... > runs/<name>/logs/main.log 2>&1 &`.
3. End the message with `./exp tail <name> -w`.
