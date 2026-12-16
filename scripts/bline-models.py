#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-models.py - the model picker behind `scripts/bline-ctl.sh models`. Python 3 standard library only.
#
#   scripts/bline-ctl.sh models list   [--all] [--json] [--models-dir DIR]
#   scripts/bline-ctl.sh models info ID [--json] [--models-dir DIR]
#   scripts/bline-ctl.sh models install ID [--yes] [--dry-run] [--models-dir DIR] [--model-dir DIR]... [--no-serve]
#
# It reads scripts/data/models-catalog.json and asks scripts/bline_models_lib.py what this box has and whether each
# model fits it (detection and the fit matrix live in that library; this file is the front end and the dispatch).
# `install` refuses a model that does not fit this box before anything is downloaded, then hands the work to the
# script that already does it: scripts/install.sh for the B-Line Qwen4 variants (the entry's install_args plus the
# flags forwarded here), scripts/download-model.sh for the upstream checkpoints - which it then tells you how to
# start (XEN_MODEL_ENV=<preset> scripts/start-server.sh). Exit codes: 0 finished (a dry run counts), 1 the model
# does not fit this box, or the script it called failed; 2 you asked for something that is not there (an unknown id,
# no catalog, no library, no terminal to answer on). It never downloads, bakes or serves anything itself, and never
# touches an API key: no key is read, put into a child's argv, printed or logged (the installers keep their keys in
# files under $BLINE_HOME).
#
# The library it loads by path answers: detect_hardware() -> {"cards": [{"model", "card_vram_gib"}, ...],
# "ram_total_gib", "ram_available_gib", "disk_free_gib"}; detect_installed_models() -> {folder: {"installed",
# "active", "path"}} or a list of those; evaluate_fit(entry, hw, installed) -> {"status": fits | fits-slower |
# needs-disk | does-not-fit, "recommended_tp", "max_copies", "reasons", "notes"}. A detector that declares no
# parameters reads the BLINE_* hooks itself; --models-dir travels as $MODELS_DIR either way.
import argparse
import importlib.util
import inspect
import json
import os
import re
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True                      # no scripts/__pycache__ left in the repo tree
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LIB_PATH = os.path.join(HERE, "bline_models_lib.py")
CATALOG_PATH = os.path.join(HERE, "data", "models-catalog.json")
INSTALL_SH = os.path.join(HERE, "install.sh")
INSTALL_DS41_SH = os.path.join(HERE, "install-ds41.sh")
DOWNLOAD_SH = os.path.join(HERE, "download-model.sh")
START_SERVER = "scripts/start-server.sh"            # printed for the user to run, never run from here
ID_RE = re.compile(r"^[a-z0-9-]+$")                 # a catalog id, the shape bline-ctl.sh passes as <id>
MIRROR_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)?$")   # what scripts/download-model.sh takes as a repo
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
BADGES = {"fits": "fits", "fits-slower": "fits (slower)", "needs-disk": "needs disk", "does-not-fit": "does not fit"}
PREFIX = {"ok": "  ok    ", "warn": "  warn  ", "info": "        ", "plan": "  + ", "stop": "  STOP  "}
GROUPS = (("bline_install_sh", "B-Line installer models (scripts/install.sh builds and serves them)"),
          ("ds41_iq", "DeepSeek (scripts/install-ds41.sh: our compact quant + DeepSeek's Engram tables, 4 cards)"),
          ("upstream_download", "Upstream Xenithium checkpoints (scripts/download-model.sh fetches them)"))


def say(kind, msg=""):
    print(PREFIX[kind] + msg)                        # the same prefixes scripts/install.sh prints


def err(msg):
    sys.stdout.flush()                                    # the lines above belong before this one, also in a pipe
    print("bline-models: %s" % msg, file=sys.stderr)


def die(msg, code=2):
    err(msg)
    raise SystemExit(code)


def load_lib():
    """scripts/bline_models_lib.py by path: the repo rule for a sibling script (importlib, never a plain import)."""
    if not os.path.isfile(LIB_PATH):
        die("no %s next to this script; the model picker needs its library" % LIB_PATH)
    spec = importlib.util.spec_from_file_location("bline_models_lib", LIB_PATH)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    missing = [n for n in ("detect_hardware", "detect_installed_models", "evaluate_fit") if not callable(getattr(lib, n, None))]
    if missing:
        die("%s does not define %s" % (LIB_PATH, ", ".join(missing)))
    return lib


def load_catalog():
    """(catalog, entries) from scripts/data/models-catalog.json, checked only enough to fail loudly."""
    try:
        with open(CATALOG_PATH, encoding="utf-8") as fh:
            catalog = json.load(fh)
    except OSError as e:
        die("cannot read the model catalog %s: %s" % (CATALOG_PATH, e.strerror or e))
    except ValueError as e:
        die("the model catalog %s is not valid JSON: %s" % (CATALOG_PATH, e))
    entries = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(entries, list) or not entries:
        die('%s has no "models" list' % CATALOG_PATH)
    ids = [e.get("id") for e in entries if isinstance(e, dict)]
    if len(ids) != len(entries) or len(set(ids)) != len(ids) or not all(ID_RE.match(i or "") for i in ids):
        die("%s has ids that are missing, repeated, or not [a-z0-9-]" % CATALOG_PATH)
    return catalog, entries


def find(entries, model_id):
    for entry in entries:
        if entry.get("id") == model_id:
            return entry
    die("no model %r in the catalog. Valid ids: %s" % (model_id, ", ".join(sorted(str(e.get("id")) for e in entries))))


def call(fn, **kwargs):
    """Call a detector with the keyword arguments it declares. One that declares none reads the BLINE_* hooks itself,
    so leaving out what it does not take is safe, and a value we do not have is not passed at all."""
    kwargs = {k: v for k, v in kwargs.items() if v}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def hardware(lib, models_dir):
    """What this box has. --models-dir is exported as $MODELS_DIR, the folder download-model.sh and the detector look
    at, whether or not the detector takes it as an argument."""
    if models_dir:
        os.environ["MODELS_DIR"] = models_dir
    hw = call(lib.detect_hardware, models_root=models_dir, bline_home=os.environ.get("BLINE_HOME"))
    return hw if isinstance(hw, dict) else {}


def installed_map(lib, models_dir):
    """{folder: state} of what is already on disk. The library may answer with a mapping of folder -> state, or with
    a list of states that name their own folder."""
    got = call(lib.detect_installed_models, models_root=models_dir, bline_home=os.environ.get("BLINE_HOME"))
    pairs = (list(got.items()) if isinstance(got, dict)
             else [(None, row) for row in (got if isinstance(got, list) else [])])
    view = {}
    for folder, row in pairs:
        if isinstance(row, str):
            folder, row = row, {"installed": True}
        if not isinstance(row, dict):
            continue
        name = row.get("local_dir_name") or row.get("id") or row.get("name") or folder
        if name:
            view[str(name)] = {"installed": bool(row.get("installed", True)), "active": bool(row.get("active")),
                               "path": str(row.get("path") or row.get("dir") or "")}
    return view


class Installed(dict):   # what evaluate_fit() is handed as `installed`: false when none of the model is on disk, so
                         # `if installed:` and `installed["installed"]` in the library read the same
    def __bool__(self): return bool(self.get("installed"))


def state_of(entry, view):
    for key in (entry.get("local_dir_name"), entry.get("id"), entry.get("preset")):
        if key and str(key) in view:
            return Installed(view[str(key)])
    return Installed({"installed": False, "active": False, "path": ""})


def fit_of(lib, entry, hw, state):
    """The library's verdict for one entry, called in the documented order (entry, hw, installed)."""
    fn = lib.evaluate_fit
    try:
        wanted = len([p for p in inspect.signature(fn).parameters.values() if p.kind is not inspect.Parameter.VAR_POSITIONAL])
    except (TypeError, ValueError):
        wanted = 3
    got = fn(entry, hw, state) if wanted >= 3 else fn(entry, hw)
    if not isinstance(got, dict):
        return {"status": "unknown", "recommended_tp": None, "max_copies": 0, "reasons": [str(got)], "notes": []}
    return got


def card_summary(hw):
    """'2 x Arc Pro B70 (32 GB)': the cards found, grouped by model."""
    counts, order = {}, []
    for card in hw.get("cards") or []:
        if not isinstance(card, dict):
            continue
        name = str(card.get("model") or card.get("name") or "card")
        vram = card.get("card_vram_gib", card.get("vram_gib"))
        if vram and "GB" not in name:
            name += " (%d GB)" % int(vram)
        if name not in counts:
            counts[name], order = 1, order + [name]
        else:
            counts[name] += 1
    return ", ".join("%d x %s" % (counts[n], n) for n in order) if order else "no supported Intel Arc card"


def banner(hw):
    ram = hw.get("ram_total_gib")
    if ram is None:
        ram = hw.get("ram_available_gib")
    disk = hw.get("disk_free_gib")
    return "Detected: %s, %s RAM, %s free disk" % (card_summary(hw), "%s GiB" % ram if ram is not None else "?",
                                                   "%s GiB" % disk if disk is not None else "?")


def group_of(entry):
    mode = entry.get("install_mode")
    if mode in dict(GROUPS):
        return mode
    return "bline_install_sh" if entry.get("tier") == "bline" else "upstream_download"


def sizes(entry):
    dl, disk = entry.get("download_gib"), entry.get("disk_need_gib")
    dl = "?" if dl is None else dl
    disk = "?" if disk is None else disk
    return "%s%s GB download, %s GB on disk" % ("~" if entry.get("download_gib_approx") and dl != "?" else "", dl, disk)


def card_line(entry):
    supported = entry.get("cards_supported") or []
    span = ", ".join(str(s) for s in supported) if supported else "?"     # not a range: 1, 2 and 4 is not 1-4
    ram = entry.get("ram_gib_by_tp") or {}
    floor = ", ".join("%s GiB on %s card%s" % (v, k, "" if k == "1" else "s") for k, v in sorted(ram.items()))
    vram_map = entry.get("min_vram_per_card_gib_by_tp") or {}
    distinct_vram = set(vram_map.values())
    if len(distinct_vram) > 1:
        vram_str = ", ".join("%s GB on %s card%s" % (v, k, "" if k == "1" else "s") for k, v in sorted(vram_map.items())) + " min VRAM"
    else:
        vram_str = "%s GB min per card" % entry.get("min_vram_per_card_gib", "?")
    line = "cards %s supported, %s recommended, %s" % (
        span, entry.get("cards_recommended", "?"), vram_str)
    return line + ("; RAM floor %s" % floor if floor else "")


def speed_lines(entry):
    measured = entry.get("measured_speeds") or {}
    out = ["measured %s: %s" % (k.replace("_", " "), v) for k, v in measured.items() if k != "source" and v]
    if measured.get("source"):
        out.append("source: %s" % measured["source"])
    return out


def payload(entry, state, fit):
    """One model as the picker reports it (the shape /ui/api/models serves too)."""
    out = dict(entry)
    out.update(fit=fit, installed=bool(state.get("installed")), active=bool(state.get("active")))
    return out


def print_row(entry, state, fit):
    status = str(fit.get("status"))
    say("ok" if status == "fits" else "stop" if status == "does-not-fit" else "warn",
        "%-14s %s  %s" % (BADGES.get(status, status), entry.get("id"), entry.get("name", "")))
    say("info", "    %s; %s" % (sizes(entry), card_line(entry)))
    for line in speed_lines(entry):
        say("info", "    %s" % line)
    if status != "fits":
        for reason in list(fit.get("reasons") or [])[:1]:
            say("info", "    %s" % reason)
    if state.get("installed") or state.get("active"):
        say("info", "    %s%s" % ("installed + active" if state.get("active") else "installed",
                                  " (%s)" % state["path"] if state.get("path") else ""))


def cmd_list(args, lib, catalog, entries):
    hw = hardware(lib, args.models_dir)
    view = installed_map(lib, args.models_dir)
    rows = []
    for entry in entries:
        state = state_of(entry, view)
        rows.append((entry, state, fit_of(lib, entry, hw, state)))
    shown = [r for r in rows if args.all or r[2].get("status") != "does-not-fit"]
    if args.json:
        print(json.dumps({"credit": catalog.get("credit"), "hardware": hw, "all": bool(args.all),
                          "models": [payload(e, s, f) for e, s, f in shown]}, indent=2))
        return 0
    print(banner(hw))
    print()
    modes = [m for m, _ in GROUPS] + [m for m in dict.fromkeys(group_of(e) for e in entries) if m not in dict(GROUPS)]
    for mode in modes:
        group = [r for r in shown if group_of(r[0]) == mode]
        if not group:
            continue
        say("info", dict(GROUPS).get(mode, mode))
        for entry, state, fit in group:
            print_row(entry, state, fit)
        print()
    hidden = len(rows) - len(shown)
    if hidden:
        say("info", "%d model(s) do not fit this box and stay hidden: `models list --all` shows them anyway." % hidden)
    return 0


def cmd_info(args, lib, catalog, entries):
    entry = find(entries, args.id)
    hw = hardware(lib, args.models_dir)
    state = state_of(entry, installed_map(lib, args.models_dir))
    fit = fit_of(lib, entry, hw, state)
    if args.json:
        print(json.dumps(dict(payload(entry, state, fit), hardware=hw), indent=2))
        return 0
    status = str(fit.get("status"))
    print("%s - %s" % (entry.get("id"), entry.get("name", "")))
    for label, value in (("variant", entry.get("variant")), ("tier", entry.get("tier")), ("arch", entry.get("arch")),
                         ("preset", entry.get("preset")), ("model folder", entry.get("local_dir_name")),
                         ("repository", entry.get("repo")), ("drafter", entry.get("drafter_repo")),
                         ("manifest", entry.get("manifest")), ("licence", entry.get("license_note"))):
        if value:
            say("info", "%-13s %s" % (label + ":", value))
    say("info", "%-13s %s" % ("size:", sizes(entry)))
    say("info", "%-13s %s" % ("cards:", card_line(entry)))
    for line in speed_lines(entry):
        say("info", "    %s" % line)
    print()
    say("ok" if status == "fits" else "stop" if status == "does-not-fit" else "warn", "fit on this box: %s" % BADGES.get(status, status))
    for reason in fit.get("reasons") or []:
        say("info", "  - %s" % reason)
    for note in fit.get("notes") or []:
        say("info", "  ! %s" % note)
    if fit.get("recommended_tp") and fit.get("max_copies"):
        say("info", "  tensor parallel %s, up to %s cop%s" % (fit["recommended_tp"], fit["max_copies"],
                                                             "y" if fit["max_copies"] == 1 else "ies"))
    on_disk = "%s%s" % (state.get("path") or entry.get("local_dir_name"), " (active)" if state.get("active") else "")
    say("info", "  on disk: %s" % (on_disk if state.get("installed") else "not installed on this box"))
    print()
    say("plan", "install: %s" % (entry.get("install_cmd") or "scripts/bline-ctl.sh models install %s" % entry.get("id")))
    # the flags `info` has not (it runs nothing) are not part of the command it shows
    argv, _script = plan_for(entry, argparse.Namespace(yes=False, dry_run=False, no_serve=False,
                                                      models_dir=args.models_dir, model_dir=[]))
    say("info", "  runs: %s" % " ".join(shlex.quote(a) for a in argv))
    if group_of(entry) in ("upstream_download", "ds41_iq"):
        say("info", "  then: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    return 0


def shell_of(script):
    """How a .sh script of this repo is run: itself when it is executable, else through bash."""
    if not os.path.isfile(script):
        die("no %s in this repository" % script)
    return [script] if os.access(script, os.X_OK) else ["bash", script]


def forwarded(args):
    """The flags this command passes on to the installer: only the ones that were given."""
    out = []
    if args.yes:
        out.append("--yes")
    if args.dry_run:
        out.append("--dry-run")
    if args.no_serve:
        out.append("--no-serve")
    if args.models_dir:
        out += ["--models-dir", args.models_dir]
    for folder in args.model_dir or []:
        out += ["--model-dir", folder]
    if getattr(args, "downloader", None):
        out += ["--downloader", args.downloader]
    for folder in getattr(args, "import_dir", None) or []:
        out += ["--import-dir", folder]
    if getattr(args, "mirror", None):
        if not MIRROR_RE.match(args.mirror):
            die("--mirror takes a plain mirror name (letters, digits, - and _)", 2)
        out += ["--mirror", args.mirror]
    return out


def plan_for(entry, args):
    """The command line `install` would run for this entry, and the script it is. Everything in it comes from the
    catalog and is checked here, so a bad catalog entry stops before anything is executed."""
    if group_of(entry) in ("bline_install_sh", "ds41_iq"):
        argv = shell_of(INSTALL_DS41_SH if group_of(entry) == "ds41_iq" else INSTALL_SH)
        for piece in entry.get("install_args") or []:
            if not isinstance(piece, str) or not piece or any(c in piece for c in "\x00\n"):
                die("the catalog's install_args for %s are not plain arguments" % entry.get("id"))
            argv.append(piece)
        return argv + forwarded(args), (INSTALL_DS41_SH if group_of(entry) == "ds41_iq" else INSTALL_SH)
    repo = entry.get("repo")
    folder = entry.get("local_dir_name") or (repo or "").rsplit("/", 1)[-1]
    if not isinstance(repo, str) or not REPO_RE.match(repo):
        die("the catalog's repo for %s is not a Hugging Face repository id" % entry.get("id"))
    if not isinstance(folder, str) or not NAME_RE.match(folder):
        die("the catalog's model folder for %s is not a single folder name" % entry.get("id"))
    return shell_of(DOWNLOAD_SH) + [repo, folder], DOWNLOAD_SH


def confirm(entry):
    """An upstream checkpoint is somebody else's licence and gigabytes: say what it is, then ask."""
    print("licence: %s" % (entry.get("license_note") or "see the repository's own licence"))
    if not sys.stdin.isatty():
        die("no terminal to ask on: run again with --yes to accept the licence and start the download", 2)
    try:
        answer = input("download %s now? [y/N] " % entry.get("id"))
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        say("stop", "not confirmed: nothing was downloaded")
        raise SystemExit(2)


def cmd_install(args, lib, catalog, entries):
    entry = find(entries, args.id)
    hw = hardware(lib, args.models_dir)
    state = state_of(entry, installed_map(lib, args.models_dir))
    fit = fit_of(lib, entry, hw, state)             # the fit gate: it runs before anything is downloaded
    status = str(fit.get("status"))
    for line in list(fit.get("reasons") or []) + list(fit.get("notes") or []):
        say("info", line)
    if status == "does-not-fit":
        say("stop", "%s does not fit this box: nothing was downloaded." % entry.get("id"))
        return 1
    upstream = group_of(entry) == "upstream_download"
    if upstream and (args.downloader or args.import_dir or args.mirror):
        say("warn", "--downloader, --import-dir and --mirror apply to B-Line pre-baked models only; this checkpoint is fetched by scripts/download-model.sh, so they are ignored")
    if status == "needs-disk":
        say("warn", "not enough free disk here: the script below checks the disk again before it writes anything")
    argv, script = plan_for(entry, args)
    shown = " ".join(shlex.quote(a) for a in argv)
    if upstream and args.dry_run:
        # scripts/download-model.sh has no --dry-run of its own: the plan is printed and nothing is fetched
        say("info", "licence: %s" % (entry.get("license_note") or "see the repository's own licence"))
        say("plan", "would run: %s" % shown)
        say("plan", "into the folder: %s" % os.path.join(
            os.environ.get("MODELS_DIR") or os.path.expanduser("~/models"), entry.get("local_dir_name") or ""))
        say("plan", "then start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
        say("ok", "dry run: nothing was downloaded")
        return 0
    if not args.yes and not args.dry_run and not sys.stdin.isatty():
        # a real run needs a yes. install.sh stops at its own question without a terminal, so say it here first;
        # --dry-run asks nothing (install.sh only prints "(would ask)" under it) and always goes through.
        die("no terminal to ask on: run again with --yes to %s"
            % ("download the checkpoint" if upstream else "download and build the model"), 2)
    if upstream and not args.yes:
        confirm(entry)      # the licence of somebody else's checkpoint, before gigabytes are fetched
    # a B-Line variant runs even under --dry-run: install.sh takes that flag itself and changes nothing with it
    say("plan", "running: %s" % shown)
    try:
        code = subprocess.call(argv, cwd=REPO)
    except OSError as e:
        die("cannot run %s: %s" % (script, e.strerror or e), 1)
    if code:
        say("stop", "%s exited %d" % (script, code))
        return code if code > 1 else 1
    if upstream:
        say("ok", "downloaded into %s" % os.path.join(os.environ.get("MODELS_DIR") or os.path.expanduser("~/models"),
                                                      entry.get("local_dir_name") or ""))
        say("plan", "start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    else:
        say("ok", "%s finished%s" % (os.path.basename(script), " (dry run: it changed nothing)" if args.dry_run else ""))
        if group_of(entry) == "ds41_iq" and not args.dry_run:
            say("plan", "start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv) or ["list"]
    ap = argparse.ArgumentParser(prog="bline-models.py", description="What B-Line can run on this box, and how to install it.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="every model, grouped, with its fit on this box")
    p.add_argument("--all", action="store_true", help="also show the models that do not fit this box")
    p.add_argument("--json", action="store_true", help="JSON instead of a table")
    p.add_argument("--models-dir", help="the models folder to look in (default $MODELS_DIR, else ~/models)")
    p = sub.add_parser("info", help="one model in full: sizes, speeds, licence, fit, install command")
    p.add_argument("id", help="the model id (`models list` shows them)")
    p.add_argument("--json", action="store_true", help="JSON instead of text")
    p.add_argument("--models-dir", help="the models folder to look in (default $MODELS_DIR, else ~/models)")
    p = sub.add_parser("install", help="install one model (refuses one that does not fit this box)")
    p.add_argument("id", help="the model id (`models list` shows them)")
    p.add_argument("--yes", action="store_true", help="answer yes to the licence question and to the installer's own")
    p.add_argument("--dry-run", action="store_true", help="print what would run, change nothing")
    p.add_argument("--models-dir", help="where the download and the built model go (passed on)")
    p.add_argument("--model-dir", action="append", default=[], help="a folder of model files already on disk (repeat; passed on)")
    p.add_argument("--no-serve", action="store_true", help="build but start nothing (passed on)")
    p.add_argument("--downloader", choices=("hf", "native"), help="B-Line installer models: native (default; scripts/bline-fetch.py: no pipx/hf needed, progress with ETA, resume, mirror fallback, checksum per file) or hf")
    p.add_argument("--import-dir", action="append", default=[], help="B-Line pre-baked models: a folder to search for model files you already have (repeat); only what is missing is downloaded")
    p.add_argument("--mirror", help="native downloader: use only this mirror (scripts/data/mirrors.json)")
    args = ap.parse_args(argv)
    catalog, entries = load_catalog()
    lib = load_lib()
    return {"list": cmd_list, "info": cmd_info, "install": cmd_install}[args.command](args, lib, catalog, entries)


if __name__ == "__main__":
    raise SystemExit(main())
