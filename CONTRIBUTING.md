# Contributing

The most welcome thing is a correction. If a number is wrong, a strobe is off or a runway light has the wrong color: [open an issue](https://github.com/coldbricks/927-lights/issues/new/choose) and say where you know it from.

**A show.** [docs/make-a-show.md](docs/make-a-show.md) explains how. You do not need the laptop: the page and `python -m lights.sheet` show everything.

**A light.** [docs/hardware.md](docs/hardware.md#add-a-light) explains how. Two rules: it is off until somebody switches it on, and when it ends it goes dark or back to exactly how it was, whatever people picked. Please say which model you tried it on, and only claim what you saw working.

**Another laptop.** The layout is made for a G835. If you have another ROG laptop with this lid, tell us what `python -m lights --any-laptop` does on it.

Before you send code:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m tests
```

`index.html` is made by `python web/build.py` (it needs `pip install fonttools`). Do not edit it by hand: run that again after changing anything in `lights/` or `web/`, or a test will remind you.
