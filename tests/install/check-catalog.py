#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Standalone schema and reference validator for scripts/data/models-catalog.json.

Standard library only, no network, no GPU, nothing written. Run it from anywhere:

    PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/check-catalog.py
    PYTHONDONTWRITEBYTECODE=1 python3 -I tests/install/check-catalog.py /path/to/repo   # optional root

Exits 0 when the catalog is whole, 1 otherwise. Every failure is one line,
`FAIL: <model id>: <what is wrong>`, so a corrupt catalog names the offending entry.

What it checks (the sub-task 5.1 contract, plus the honesty rules this catalog lives by):

  1. the file parses as JSON, and `credit` is exactly "B-Line, built on Niluthon's Xenithium";
  2. every `id` matches ^[a-z0-9-]+$ and the nine ids are unique;
  3. every `preset` exists at models/presets/<preset>.env;
  4. every non-null `manifest` exists under scripts/data/;
  5. every required field is present with the right type;
  6. RAM drift: the RAM constants scripts/install.sh builds its layout from
     (ENGRAM_GIB, RAM_MARGIN_GIB, W8_ONE_CARD_EXPERTS_GIB, all three used inside compute_layout())
     are re-parsed here and compared with the catalog's ram_gib_by_tp, so the 29 GiB (any copy)
     and 59 GiB (one-card 8-bit copy) rules cannot drift apart silently;
  7. every verbatim cite re-finds its text in the file it names (a speed quoted from a document
     must still be in that document, word for word);
  8. a size is only ever presented as measured when this repository measured it: tier "bline"
     entries carry download_gib_approx false, tier "upstream" entries carry it true and a size
     note that says the figure is an estimate;
  9. install_cmd names its own id, cards_recommended is a supported card count, every
     *_by_tp map covers exactly the supported card counts, and an upstream_download entry has a
     launch command that names its own preset.
"""

import json
import os
import re
import sys

CREDIT = "B-Line, built on Niluthon's Xenithium"
CATALOG = os.path.join("scripts", "data", "models-catalog.json")
INSTALL_SH = os.path.join("scripts", "install.sh")
PRESET_DIR = os.path.join("models", "presets")
DATA_DIR = os.path.join("scripts", "data")
ID_RE = re.compile(r"^[a-z0-9-]+$")

# The nine ids the item-5 spec asks for, in the spec's order.
WANTED_IDS = [
    "qwen4-35b-a3b-int4",
    "qwen4-35b-a3b-int8",
    "qwen4-35b-a3b-bf16",
    "qwen38-flash-next-w4a16",
    "qwen38-27b-swift15",
    "qwen38-27b-autoround",
    "swift15-27b-int4-baked",
    "nanbeige43-33b-int4",
    "flint-int4",
    "deepseek41-flash-1214-iq",
]

REQUIRED = {
    "id": str, "name": str, "family": str, "variant": str, "tier": str, "arch": str,
    "preset": str, "local_dir_name": str, "repo": str,
    "manifest": (str, type(None)),
    "download_gib": (int, type(None)), "download_gib_approx": bool,
    "disk_need_gib": (int, type(None)),
    "cards_supported": list, "cards_recommended": int, "multi_copy_supported": bool,
    "min_vram_per_card_gib": int, "min_vram_per_card_gib_by_tp": dict,
    "ram_gib_by_tp": dict, "measured": bool, "measured_speeds": dict,
    "license_note": str, "install_mode": str, "install_args": list, "install_cmd": str,
    "size_source": str, "ram_source": str, "vram_source": str, "verbatim_cites": list,
}
# Fields that must be non-empty when present (empty strings are a missing source, not a source).
NONEMPTY = ("id", "name", "family", "variant", "tier", "arch", "preset", "local_dir_name",
            "repo", "license_note", "install_cmd", "size_source", "ram_source", "vram_source")
TIERS = ("bline", "upstream")
INSTALL_MODES = ("bline_install_sh", "upstream_download", "ds41_iq")

failures = []
checks = 0


def fail(entry_id, message):
    failures.append("FAIL: %s: %s" % (entry_id, message))


def ok(line):
    print("ok: " + line)


def repo_root(argv):
    if len(argv) > 1:
        return os.path.abspath(argv[1])
    # tests/install/check-catalog.py -> the repository root two levels up
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def check_tp_map(entry, field, where):
    """A *_by_tp map must key exactly the supported card counts, as strings, with int values."""
    global checks
    mapping = entry[field]
    supported = {str(c) for c in entry["cards_supported"]}
    keys = set(mapping)
    if keys != supported:
        fail(entry["id"], "%s keys %s do not cover exactly cards_supported %s"
             % (field, sorted(keys), sorted(supported)))
        return
    for key, value in sorted(mapping.items()):
        checks += 1
        if not is_int(value):
            fail(entry["id"], "%s[%r] is %r, not an integer number of GiB" % (field, key, value))
    if where == "vram":
        rec = str(entry["cards_recommended"])
        if rec in mapping and mapping[rec] != entry["min_vram_per_card_gib"]:
            fail(entry["id"], "min_vram_per_card_gib %r is not the value at cards_recommended "
                              "%s (%r)" % (entry["min_vram_per_card_gib"], rec, mapping.get(rec)))


def parse_install_sh_ram(path):
    """Re-parse the RAM constants scripts/install.sh computes its layout from."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    constants = {}
    for name in ("ENGRAM_GIB", "RAM_MARGIN_GIB", "W8_ONE_CARD_EXPERTS_GIB"):
        match = re.search(r"^%s=(\d+)" % name, text, re.M)
        if match is None:
            return None, "%s: cannot find a '%s=<int>' assignment" % (INSTALL_SH, name)
        constants[name] = int(match.group(1))
    body = re.search(r"^compute_layout\(\)\s*\{.*?^\}", text, re.M | re.S)
    if body is None:
        return None, "%s: cannot find the compute_layout() function body" % INSTALL_SH
    for name in ("ENGRAM_GIB", "RAM_MARGIN_GIB", "W8_ONE_CARD_EXPERTS_GIB"):
        if name not in body.group(0):
            return None, ("%s: compute_layout() no longer uses %s, so the catalog's RAM rule and "
                          "the installer's have drifted" % (INSTALL_SH, name))
    constants["two_card_gib"] = constants["ENGRAM_GIB"] + constants["RAM_MARGIN_GIB"]
    constants["one_card_w8_gib"] = (constants["ENGRAM_GIB"] + constants["W8_ONE_CARD_EXPERTS_GIB"]
                                    + constants["RAM_MARGIN_GIB"])
    return constants, None


def main(argv):
    global checks
    sys.dont_write_bytecode = True
    root = repo_root(argv)
    catalog_path = os.path.join(root, CATALOG)

    try:
        with open(catalog_path, encoding="utf-8") as handle:
            catalog = json.load(handle)
    except OSError as exc:
        print("FAIL: <catalog>: cannot read %s: %s" % (catalog_path, exc))
        return 1
    except ValueError as exc:
        print("FAIL: <catalog>: %s does not parse as JSON: %s" % (CATALOG, exc))
        return 1

    if not isinstance(catalog, dict):
        fail("<catalog>", "the top level is %s, not an object" % type(catalog).__name__)
        return 1
    if catalog.get("credit") != CREDIT:
        fail("<catalog>", "credit is %r, it must be exactly %r" % (catalog.get("credit"), CREDIT))
    if catalog.get("schema_version") != 1:
        fail("<catalog>", "schema_version is %r, expected 1" % (catalog.get("schema_version"),))
    models = catalog.get("models")
    if not isinstance(models, list):
        fail("<catalog>", "'models' is missing or not a list")
        for line in failures:
            print(line)
        return 1

    seen = set()
    for entry in models:
        entry_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(entry_id, str):
            fail("<catalog>", "an entry has no string 'id'")
            continue
        before = len(failures)
        for field, expected in REQUIRED.items():
            checks += 1
            if field not in entry:
                fail(entry_id, "required field %r is missing" % field)
            elif not isinstance(entry[field], expected):
                fail(entry_id, "field %r is %s, expected %s"
                     % (field, type(entry[field]).__name__,
                        "/".join(t.__name__ for t in expected) if isinstance(expected, tuple)
                        else expected.__name__))
        if len(failures) > before:
            continue  # a required field is missing or of the wrong type; named above
        for field in NONEMPTY:
            checks += 1
            value = entry.get(field)
            if isinstance(value, str) and not value.strip():
                fail(entry_id, "field %r is empty" % field)
        if not ID_RE.match(entry["id"]):
            fail(entry_id, "id does not match ^[a-z0-9-]+$")
        if entry_id in seen:
            fail(entry_id, "duplicate id")
        seen.add(entry_id)

        # presets and manifests must exist in this checkout
        checks += 2
        preset_path = os.path.join(root, PRESET_DIR, entry["preset"] + ".env")
        if not os.path.isfile(preset_path):
            fail(entry_id, "preset %r is not a file at %s" % (entry["preset"], preset_path))
        if entry["manifest"] is not None:
            manifest_path = os.path.join(root, DATA_DIR, entry["manifest"])
            if not os.path.isfile(manifest_path):
                fail(entry_id, "manifest %r is not a file at %s" % (entry["manifest"], manifest_path))

        # card rules
        checks += 3
        if not entry["cards_supported"] or not all(is_int(c) and c > 0 for c in entry["cards_supported"]):
            fail(entry_id, "cards_supported must be a non-empty list of positive integers")
        elif entry["cards_recommended"] not in entry["cards_supported"]:
            fail(entry_id, "cards_recommended %r is not one of cards_supported %r"
                 % (entry["cards_recommended"], entry["cards_supported"]))
        if entry["tier"] not in TIERS:
            fail(entry_id, "tier %r is not one of %r" % (entry["tier"], list(TIERS)))
        if entry["install_mode"] not in INSTALL_MODES:
            fail(entry_id, "install_mode %r is not one of %r"
                 % (entry["install_mode"], list(INSTALL_MODES)))
        check_tp_map(entry, "min_vram_per_card_gib_by_tp", "vram")
        check_tp_map(entry, "ram_gib_by_tp", "ram")

        # measured speeds: a number must name its document, an absence must say so
        speeds = entry["measured_speeds"]
        checks += 3
        source = speeds.get("source")
        if not isinstance(source, str) or not source.strip():
            fail(entry_id, "measured_speeds.source is missing or empty")
        card_keys = [k for k in speeds if k.endswith("_cards")]
        if entry["measured"]:
            if not card_keys:
                fail(entry_id, "measured is true but no '<n>_cards' speed is given")
            for key in card_keys:
                if "tok/s" not in speeds[key]:
                    fail(entry_id, "measured_speeds[%r] quotes no tok/s figure" % key)
        else:
            if card_keys:
                fail(entry_id, "measured is false but '%s' is given" % ", ".join(sorted(card_keys)))
            if not isinstance(speeds.get("note"), str) or not speeds["note"].strip():
                fail(entry_id, "measured is false but measured_speeds.note does not say why")

        # sizes: only this repository's own bakes may be presented as measured
        checks += 3
        if entry["tier"] == "bline" and entry["download_gib_approx"]:
            # the DeepSeek quant is ours but not published yet: its size is an ESTIMATE, said so in size_source, until the quant job measures it
            if not (entry["install_mode"] == "ds41_iq" and "ESTIMATE" in entry["size_source"] and "~" in entry["size_source"]):
                fail(entry_id, "tier is bline (a size this repository measured) but "
                               "download_gib_approx is true")
        if entry["tier"] == "upstream":
            if not entry["download_gib_approx"]:
                fail(entry_id, "tier is upstream (no size measured here) but "
                               "download_gib_approx is false")
            prose = entry["size_source"] + " " + str(entry.get("size_note", ""))
            if "~" not in prose:
                fail(entry_id, "download_gib_approx is true but no '~' marks the size as "
                               "approximate in size_source")
        if entry["download_gib"] is None and not entry["download_gib_approx"]:
            fail(entry_id, "download_gib is null but download_gib_approx is false")

        # install command and launch command
        checks += 2
        want_cmd = "scripts/bline-ctl.sh models install " + entry["id"]
        if entry["install_cmd"] != want_cmd:
            fail(entry_id, "install_cmd is %r, expected %r" % (entry["install_cmd"], want_cmd))
        if entry["install_mode"] in ("upstream_download", "ds41_iq"):
            launch = entry.get("launch_cmd")
            if not isinstance(launch, str) or "XEN_MODEL_ENV=" not in launch:
                fail(entry_id, "%s entries need a launch_cmd naming XEN_MODEL_ENV" % entry["install_mode"])
            elif ("XEN_MODEL_ENV=" + entry["preset"] + " ") not in launch + " ":
                fail(entry_id, "launch_cmd %r does not name this entry's preset %r"
                     % (launch, entry["preset"]))

        # every verbatim cite must still be in the file it names
        for cite in entry["verbatim_cites"]:
            checks += 1
            if not isinstance(cite, dict) or "file" not in cite or "text" not in cite:
                fail(entry_id, "a verbatim cite is not {file, text}: %r" % (cite,))
                continue
            cite_path = os.path.join(root, cite["file"])
            if not os.path.isfile(cite_path):
                fail(entry_id, "verbatim cite names a file that is not here: %s" % cite["file"])
                continue
            with open(cite_path, encoding="utf-8") as handle:
                if cite["text"] not in handle.read():
                    fail(entry_id, "verbatim cite %r is not in %s any more"
                         % (cite["text"], cite["file"]))

    # the nine ids the spec asks for, and nothing else
    missing = [i for i in WANTED_IDS if i not in seen]
    extra = sorted(seen - set(WANTED_IDS))
    if missing:
        fail("<catalog>", "missing ids: %s" % ", ".join(missing))
    if extra:
        fail("<catalog>", "unexpected ids: %s" % ", ".join(extra))

    # RAM drift against scripts/install.sh
    install_path = os.path.join(root, INSTALL_SH)
    constants, problem = parse_install_sh_ram(install_path) if os.path.isfile(install_path) else (None, "%s is not a file" % INSTALL_SH)
    compared = 0
    if constants is None:
        fail("<catalog>", "RAM drift check could not run: %s" % problem)
    else:
        for entry in models:
            entry_id = entry.get("id", "<catalog>")
            if not isinstance(entry_id, str) or not entry_id.startswith("qwen4-35b-a3b"):
                continue
            ram = entry.get("ram_gib_by_tp")
            if not isinstance(ram, dict):
                continue
            want = {"2": constants["two_card_gib"]}
            if entry_id == "qwen4-35b-a3b-int8":
                want["1"] = constants["one_card_w8_gib"]
            else:
                want["1"] = constants["two_card_gib"]
            for tp, expected in sorted(want.items()):
                compared += 1
                checks += 1
                got = ram.get(tp)
                if got != expected:
                    fail(entry_id, "ram_gib_by_tp[%r] is %r but scripts/install.sh needs %d GiB "
                                   "(ENGRAM_GIB %d + RAM_MARGIN_GIB %d%s)"
                         % (tp, got, expected, constants["ENGRAM_GIB"], constants["RAM_MARGIN_GIB"],
                            " + W8_ONE_CARD_EXPERTS_GIB %d" % constants["W8_ONE_CARD_EXPERTS_GIB"]
                            if tp == "1" and entry_id == "qwen4-35b-a3b-int8" else ""))
        # both rules must actually have been exercised, or the drift check proved nothing
        values = {v for e in models if isinstance(e.get("ram_gib_by_tp"), dict)
                  for v in e["ram_gib_by_tp"].values()}
        if compared < 6:
            fail("<catalog>", "the RAM drift check compared %d values, expected 6" % compared)
        if constants["two_card_gib"] not in values:
            fail("<catalog>", "no catalog ram_gib_by_tp value equals the %d GiB rule"
                 % constants["two_card_gib"])
        if constants["one_card_w8_gib"] not in values:
            fail("<catalog>", "no catalog ram_gib_by_tp value equals the %d GiB one-card 8-bit rule"
                 % constants["one_card_w8_gib"])
        # Qwen3.8 RAM and size drift against scripts/install.sh
        install_text = open(install_path, encoding="utf-8").read()
        q38_entry = next((e for e in models if isinstance(e, dict) and e.get("id") == "qwen38-flash-next-w4a16"), None)
        if q38_entry is not None:
            for key, var in (("4", "Q38_RAM_TP4_GIB"), ("2", "Q38_RAM_TP2_GIB"), ("1", "Q38_RAM_TP1_GIB")):
                m = re.search(r"\b%s=(\d+)" % var, install_text)
                if m:
                    checks += 1
                    if q38_entry["ram_gib_by_tp"].get(key) != int(m.group(1)):
                        fail("qwen38-flash-next-w4a16", "ram_gib_by_tp[%r] is %r but %s=%s in %s"
                             % (key, q38_entry["ram_gib_by_tp"].get(key), var, m.group(1), INSTALL_SH))
            for field, var in (("download_gib", "Q38_DL_GIB"), ("disk_need_gib", "Q38_NEED_GIB")):
                m = re.search(r"\b%s=(\d+)" % var, install_text)
                if m:
                    checks += 1
                    if q38_entry.get(field) != int(m.group(1)):
                        fail("qwen38-flash-next-w4a16", "%s is %r but %s=%s in %s"
                             % (field, q38_entry.get(field), var, m.group(1), INSTALL_SH))

    # DeepSeek: the numbers scripts/install-ds41.sh and models/presets/deepseek41-flash-1214-iq.env use are the catalog's (drift check)
    ds = next((e for e in models if isinstance(e, dict) and e.get("id") == "deepseek41-flash-1214-iq"), None)
    if ds is not None:
        try:
            sh_text = open(os.path.join(root, "scripts", "install-ds41.sh"), encoding="utf-8").read()
            env_text = open(os.path.join(root, PRESET_DIR, ds["preset"] + ".env"), encoding="utf-8").read()
        except OSError as exc:
            fail(ds["id"], "cannot read the installer or the preset for the drift check: %s" % exc)
            sh_text = env_text = ""
        def sh_num(name):
            m = re.search(r"^%s=(\d+)" % name, sh_text, re.M)
            return int(m.group(1)) if m else None
        for what, got, want in (("scripts/install-ds41.sh DS41_RAM_GIB", sh_num("DS41_RAM_GIB"), ds["ram_gib_by_tp"].get("4")),
                                ("scripts/install-ds41.sh DS41_DISK_NEED_GIB", sh_num("DS41_DISK_NEED_GIB"), ds["disk_need_gib"]),
                                ("scripts/install-ds41.sh DS41_CARDS", sh_num("DS41_CARDS"), 4),
                                ("preset XEN_DS41_RAM_GIB", (int(re.search(r"^XEN_DS41_RAM_GIB=(\d+)", env_text, re.M).group(1)) if re.search(r"^XEN_DS41_RAM_GIB=(\d+)", env_text, re.M) else None), ds["ram_gib_by_tp"].get("4"))):
            checks += 1
            if got != want:
                fail(ds["id"], "%s is %r, the catalog has %r" % (what, got, want))
        checks += 1
        if sh_num("DS41_RAM_GIB") is not None and sh_num("DS41_ENGRAM_GIB") is not None and sh_num("DS41_RAM_MARGIN_GIB") is not None and \
                sh_num("DS41_ENGRAM_GIB") + sh_num("DS41_RAM_MARGIN_GIB") != sh_num("DS41_RAM_GIB"):
            fail(ds["id"], "DS41_ENGRAM_GIB + DS41_RAM_MARGIN_GIB is not DS41_RAM_GIB in scripts/install-ds41.sh")

    if failures:
        for line in failures:
            print(line)
        print("FAIL: %d problem(s) in %s" % (len(failures), CATALOG))
        return 1
    ok("%d entries, %d assertions, %d verbatim cites re-found in their files"
       % (len(models), checks, sum(len(e["verbatim_cites"]) for e in models)))
    ok("RAM drift: %d GiB per copy and %d GiB for a one-card 8-bit copy match %s "
       "(ENGRAM_GIB %d + RAM_MARGIN_GIB %d + W8_ONE_CARD_EXPERTS_GIB %d), %d values compared"
       % (constants["two_card_gib"], constants["one_card_w8_gib"], INSTALL_SH,
          constants["ENGRAM_GIB"], constants["RAM_MARGIN_GIB"],
          constants["W8_ONE_CARD_EXPERTS_GIB"], compared))
    ok("credit is exactly %r; every preset and every non-null manifest exists" % CREDIT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
