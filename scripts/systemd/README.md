# systemd deployment (alternative to cron)

Copy `sector-predictor@.service` to `/etc/systemd/system/` and create timers per
market run. Example timer for the US open (`sector-predictor@open-US.timer`):

```ini
[Unit]
Description=US open run for Sector Ensemble Predictor

[Timer]
OnCalendar=Mon..Fri 09:35 America/New_York
Persistent=true
Unit=sector-predictor@open-US.service

[Install]
WantedBy=timers.target
```

Create analogous timers for `close-US`, `open-CN`, `close-CN`, `open-EU`,
`close-EU` (adjust `OnCalendar` times/timezones per market), then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now sector-predictor@open-US.timer   # ...and the rest
```

Most people will find `scripts/crontab.example` simpler; use whichever you
prefer.
