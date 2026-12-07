#!/usr/bin/env python3
"""Regenerate Pandora's Markdown environment reference from the source tree."""

import argparse
import ast
from collections import defaultdict
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "environment.md"
PLAY = "apps/pandora/src/play.rs"
MENU = "crates/victory-gpu/src/host/menu.rs"
KEY = r"[A-Za-z_][A-Za-z_0-9]+"
PROJECT_KEY = r"(?:VICTORY|PANDORA)_[A-Z_0-9]+"
QUOTED_KEY = rf'"({KEY})"'
RUST_TOKEN = re.compile(
    r'(?P<line>//[^\n]*)|(?P<block>/\*)|'
    r'\b(?:b|c)?r(?P<hash>\#*)".*?"(?P=hash)|'
    r'(?:\b[bc])?"(?:\\.|[^"\\])*"|'
    r"'(?:\\.|[^'\\\n])'",
    re.DOTALL,
)
BLOCK_BOUNDARY = re.compile(r"/\*|\*/")

# The wrapper names below take the environment key as their first argument.
# Scope overloaded names to the file where they forward to an env reader.
WRAPPERS = {
    PLAY: "on",
    MENU: "get set",
    "crates/victory-core/src/config.rs": "env env_path",
    "crates/victory-gpu/src/draw.rs": "parse",
    "crates/victory-gpu/src/host.rs": "of",
    "crates/victory-gpu/src/indirect/pandora_native.rs": "zero!",
    "crates/victory-gpu/src/pandora_pagebuf.rs": "number",
    "crates/victory-gpu/src/pandora_pagetiles.rs": "read",
    "crates/victory-gpu/src/queue/behind.rs": "number",
    "crates/victory-gpu/src/save_share.rs": "env",
    "crates/victory-gpu/src/shadow.rs": "env_mb",
    "crates/victory-gpu/src/streamline.rs": "on var",
    "crates/victory-gpu/src/timeline/record.rs": "number",
    "crates/victory-gpu/tests/replay_big.rs": "number",
    "crates/victory-hle/src/modules/dstorage.rs": "number",
    "crates/victory-hle/src/modules/gameinput.rs": "num",
    "crates/victory-hle/src/modules/lifecycle.rs": "enabled",
    "crates/victory-shader/src/emit/mod.rs": "texts file",
}
COMMON_READERS = (
    r"(?:\b(?:std::)?env::var(?:_os)?|\b(?:asked_for|toggled|option_env|env)!"
    r"|\b(?:switch::on|hot::var|hot::on|hot::exact))"
)
DIRECT_READ = re.compile(rf'(?P<reader>{COMMON_READERS})\s*\(\s*{QUOTED_KEY}')
CONST = re.compile(rf'\bconst\s+(\w+)\s*:\s*&(?:\x27static\s+)?str\s*=\s*{QUOTED_KEY}')
CONST_READ = re.compile(rf'(?P<reader>{COMMON_READERS})\s*\(\s*(?:&|super::)?([A-Z][A-Z_0-9]+)\b')
PS_READ = re.compile(r'\$env:(\w+)|GetEnvironmentVariable\(\s*[\x27"](\w+)[\x27"]', re.I)
CMD_READ = re.compile(r"%(\w+)%|\bif\s+not\s+defined\s+(\w+)", re.I)
ITERATED_READ = re.compile(
    rf'\[\s*"{KEY}"(?:\s*,\s*"{KEY}")+\s*,?\s*\]'
    r'\s*\.(?:iter\(\)\s*\.)?(?:any|map|filter_map)\([^\n;]*?env::var(?:_os)?\('
)
TEST_MODULE = re.compile(
    r'#\[cfg\((?:test|all\(test,[^\n]*?\))\)\]\s*(?:#\[[^\n]*\]\s*)*mod\s+\w+\s*\{'
)
ENV_SET = re.compile(rf'\b(?:set|insert)\(\s*"({PROJECT_KEY})"')
ENV_CONST = re.compile(r'const (SETTINGS|KEPT): [^=]+ = &\[(.*?)^\];', re.S | re.M)
MENU_ITEM = re.compile(r'Item \{ var: ("[^"]+"|\w+), label: "([^"]+)", .*?live: (true|false)')

# Values assembled by play.rs from options, files and runtime discovery.
PLAY_DERIVED = {
    "VICTORY_DLSS": "1 with DLSS selected and Streamline available",
    "VICTORY_DLSS_MODE": "`quality` with DLSS available",
    "VICTORY_ENGINE_GEOMETRY": "1 for play and double-click",
    "VICTORY_ENGINE_TEXTURES": "1 for play and double-click",
    "VICTORY_FIDELITYFX_DIR": "SDK directory if discovered for the selected mode",
    "VICTORY_FRAMEGEN": "1 if DLSS Frame Generation is selected or ready",
    "VICTORY_FRAMEGEN_ROOM_RESERVE": "1 with a launcher frame generation reserve",
    "VICTORY_FRAMEGEN_X": "chosen multiplier, or 0 when ready",
    "VICTORY_FRAME_INTERVAL_US": "1000 (uncapped menu choice)",
    "VICTORY_FSR_FRAMEGEN": "1 for eligible FSR 3, 4 for experimental FSR 4",
    "VICTORY_GPU_DESCRIPTORS": "1 for play and double-click",
    "VICTORY_LOG_FILE": "new play log under the launcher home",
    "VICTORY_MENU_ARGS": "restart arguments",
    "VICTORY_MENU_CONSOLE": "graphics preset or `series-x`",
    "VICTORY_MENU_CWD": "launcher working directory if available",
    "VICTORY_MENU_DLSS": "`quality` with Streamline, otherwise `off`",
    "VICTORY_MENU_EXE": "selected title executable",
    "VICTORY_MENU_FG_TYPE": "`auto`",
    "VICTORY_MENU_FILE": "`victory-settings.txt` under the launcher home",
    "VICTORY_MENU_FPS": "1000 (uncapped menu choice)",
    "VICTORY_MENU_FRAMEGEN": "0 (off)",
    "VICTORY_MENU_PLAY": "running Pandora executable",
    "VICTORY_MENU_PRESET": "saved graphics preset, otherwise `custom`",
    "VICTORY_MENU_RES": "graphics preset or `1440`",
    "VICTORY_MENU_S_RES": "`720` at default quality",
    "VICTORY_MENU_WINDOWED": "1 for a double-click launch and its F1 restarts",
    "VICTORY_MFG_UNLOCKER": "1 if enabled in the launcher's prompt",
    "VICTORY_MFG_UNLOCKER_DLL": "mod DLL path when enabled for DLSS Frame Generation",
    "VICTORY_NATIVE": "1 for play and double-click",
    "VICTORY_NATIVE_1440P": "1 for Series X at 1440p",
    "VICTORY_PC_FSR": "1 for the experimental FSR 4 selection",
    "VICTORY_RENDER_1080P": "1 for Series X with 1080p to 1440p selected",
    "VICTORY_STREAMLINE_DIR": "Streamline directory if found for DLSS, otherwise inherited if set",
    "VICTORY_TEXTURE_ROOM_PERCENT": "80 with frame generation on, 86 when ready",
}
UNSAFE_DEFAULTS = {
    "VICTORY_INPLACE": "`0` (keep off)",
    "VICTORY_INPLACE_PROBE": "off (keep off)",
}
EARLY_PLAY = {"VICTORY_CLEAR_SHADERS", "VICTORY_PRELOAD"}
USER_PATHS = {
    "VICTORY_CONFIG", "VICTORY_CACHE_DIR", "VICTORY_DATA_DIR", "VICTORY_GAME_DIR",
    "VICTORY_HOME", "VICTORY_STREAMLINE_DIR", "VICTORY_FIDELITYFX_DIR", "VICTORY_LOG",
}
DIAGNOSTICS = {
    "VICTORY_CPU_FRAME_TRACE",
    "VICTORY_AB", "VICTORY_BENCH_DIR", "VICTORY_CAPTURE", "VICTORY_CAPTURE_DISPATCHES", "VICTORY_FAULT_BOOK", "VICTORY_NATIVE_SHADOW",
    "VICTORY_RECORD", "VICTORY_RECORD_ALWAYS", "VICTORY_RECORD_AT", "VICTORY_RECORD_FRAMES",
    "VICTORY_TIMELINE", "VICTORY_TIMELINE_AT", "VICTORY_TIMELINE_FRAMES", "VICTORY_TIMELINE_STALL",
}
RUNTIME_DEFAULTS = {
    **UNSAFE_DEFAULTS,
    "VICTORY_ADAPTER": "automatic adapter selection",
    "VICTORY_CACHE_DIR": "`[paths].cache_dir` or `<home>/cache`",
    "VICTORY_CARD_BUFFERS": "off with checked engine queues, on otherwise",
    "VICTORY_CONFIG": "`victory.toml` in the working directory if present",
    "VICTORY_DATA_DIR": "`[paths].data_dir` or `<home>/data`",
    "VICTORY_DLSS_MODE": "`quality`, or `dlaa` with frame generation alone",
    "VICTORY_DLSS_PRESET": "SDK default (0)",
    "VICTORY_DSTORAGE_PRIORITY": "-1",
    "VICTORY_ENGINE_TEXTURES": "off",
    "VICTORY_FILE_BACKED_PAGES": "`[paths].physical_pages_dir` if configured",
    "VICTORY_GAME_DIR": "`[paths].game_dir` if configured",
    "VICTORY_HOME": "Windows `%LOCALAPPDATA%/victory`",
    "VICTORY_KEYMAP": "shipped `config/keymap.txt` in mouse and keyboard mode, unless a legacy file is selected",
    "VICTORY_LIBRARY_KEEP_MB": "`1024` for direct runs. Play retains its prepared library",
    "VICTORY_LOG": "`RUST_LOG` or `info`",
    "VICTORY_MENU_FILE": "`<home>/victory-settings.txt`",
    "VICTORY_MOUSE_LOOK": "0.15 degrees per raw mouse count, or `VICTORY_MOUSE_SENS` if set",
    "VICTORY_PRELOAD_JOBS": "each preload step's worker limit",
    "VICTORY_PROMPTS": "kept by play with no settings reader",
    "VICTORY_TEST_TITLES": "`[paths].test_titles` (empty by default)",
}


def git_files():
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    return sorted(set(raw.decode().split("\0")) - {""})


def rust_without_comments(source):
    """Blank comments while preserving source lines and quoted tokens."""
    parts = []
    end = 0
    while match := RUST_TOKEN.search(source, end):
        parts.append(source[end:match.start()])
        end = match.end()
        if match.lastgroup == "block":
            depth = 1
            while depth and (boundary := BLOCK_BOUNDARY.search(source, end)):
                depth += 1 if boundary[0] == "/*" else -1
                end = boundary.end()
        token = source[match.start():end]
        if match.lastgroup in {"line", "block"}:
            token = re.sub(r"[^\n]", " ", token)
        parts.append(token)
    parts.append(source[end:])
    return "".join(parts)


def source_line(source, offset):
    return source.count("\n", 0, offset) + 1


def sources():
    return {
        name: (ROOT / name).read_text(encoding="utf-8-sig")
        for name in git_files()
        if Path(name).suffix in {".rs", ".ps1", ".cmd", ".py"} and (ROOT / name).is_file()
    }


DELIMITER = re.compile(r"[(){}\[\]]")


def closing(source, opening):
    """Find the end of one Rust argument list or block."""
    depth = 1
    for match in DELIMITER.finditer(source, opening + 1):
        depth += 1 if match[0] in "({[" else -1
        if depth == 0:
            return match.start()
    raise ValueError(f"unclosed expression at line {source_line(source, opening)}")


def test_ranges(path, source):
    stem = Path(path).stem
    if "tests" in path.split("/") or stem == "tests" or stem.endswith("_tests"):
        return [(0, len(source))]
    clean = RUST_TOKEN.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    return [(m.start(), closing(clean, m.end() - 1)) for m in TEST_MODULE.finditer(clean)]


def discover_rust(path, source):
    source = rust_without_comments(source)
    constants = defaultdict(list)
    for const in CONST.finditer(source):
        constants[const[1]].append((const.start(), const[2]))
    tests = test_ranges(path, source)
    readers = list(DIRECT_READ.finditer(source))
    const_readers = list(CONST_READ.finditer(source))
    if path in WRAPPERS:
        wrappers = "|".join(re.escape(name) for name in WRAPPERS[path].split())
        readers.extend(re.finditer(
            rf'(?<![.\w])(?P<reader>{wrappers})\s*\(\s*{QUOTED_KEY}', source
        ))
        const_readers.extend(re.finditer(
            rf'(?<![.\w])(?P<reader>{wrappers})\s*\(\s*([A-Z][A-Z_0-9]+)\b', source
        ))

    def row(key, start, end, reader, default=None):
        line = source_line(source, start)
        if reader in {"env!", "option_env!"} or path.endswith("/build.rs"):
            role = "build"
        elif any(a <= start < b for a, b in tests):
            role = "test"
        elif "/examples/" in path or "/benches/" in path:
            role = "example"
        else:
            role = "runtime"
        return key, (path, line, role, default or reader_default(reader, source, start, end))

    for reader in readers:
        yield row(reader[2], reader.start(), reader.end(), reader["reader"])
    for reader in const_readers:
        definitions = constants.get(reader[2], [])
        before = [key for pos, key in definitions if pos < reader.start()]
        if before or len(definitions) == 1:
            key = before[-1] if before else definitions[0][1]
            yield row(key, reader.start(), reader.end(), reader["reader"])
    for match in ITERATED_READ.finditer(source):
        for key in re.findall(QUOTED_KEY, match[0][:match[0].index("]")]):
            yield row(key, match.start(), match.end(), "iterated", "unset")
    if path == MENU:
        # A PowerShell command string reads the restart target for script callers.
        match = re.search(r'\$env:(VICTORY_MENU_EXE)', source)
        if match:
            yield row(match[1], match.start(), match.end(), "restart", "unset")
    if path.endswith("/emit/cost.rs"):
        for match in re.finditer(rf'\(Rewrite::\w+,\s*{QUOTED_KEY}', source):
            yield row(match[1], match.start(), match.end(), "rewrite", "on")


def format_default(expr):
    expr = " ".join(expr.strip().split())
    if expr in {"true", "false"}:
        return "on" if expr == "true" else "off"
    if re.fullmatch(r'(?:-?[\d_.]+|[A-Z_][A-Z_0-9]*|"[^"]*"|[\w:]+::[\w:]+)', expr):
        return f"`{expr.strip(chr(34))}`" if expr != '""' else "empty"
    return None


METHOD = re.compile(r'\s*\.\s*(\w+)(?:::[^()\n]*)?\(')
LITERAL_ARG = re.compile(r'^\s*([^,(){}]+?)\s*(?:[,)]|$)')


def reader_default(reader, source, start, end):
    suffix = source[end:end + 600].lstrip()
    if reader == "toggled!" or reader == "zero!":
        return "on"
    if reader == "asked_for!":
        if suffix.startswith(","):
            other = re.match(rf',\s*(?:crate::)?asked_for!\(\s*"({PROJECT_KEY})"', suffix)
            return f"follows `{other[1]}`" if other else "conditional"
        return "off"
    if reader in {"on", "switch::on", "hot::on", "hot::exact", "enabled"}:
        return "off"
    if reader in {"env!", "option_env!"}:
        return "set by Cargo/build script" if reader == "env!" else "unset if unavailable at build"

    argument = LITERAL_ARG.match(suffix[1:]) if suffix.startswith(",") else None
    if argument and reader in {"number", "num", "read"}:
        return format_default(argument[1])
    if not suffix.startswith(")"):
        return None

    offset = 1
    default = "empty" if reader == "get" else "unset"
    while method := METHOD.match(suffix, offset):
        try:
            offset = closing(suffix, method.end() - 1) + 1
        except ValueError:
            return "conditional"
        argument = LITERAL_ARG.match(suffix[method.end():offset])
        if method[1] in {"unwrap_or", "map_or"} and argument:
            return format_default(argument[1]) or "conditional"
        if method[1] == "unwrap_or_default":
            return "type default"
        if method[1] in {"map_or_else", "unwrap_or_else", "or_else", "or"}:
            return "conditional"
        if method[1] in {"is_some_and", "is_ok_and", "is_some", "is_ok"}:
            return "off"
        if method[1] in {"is_none_or", "is_err", "is_none"}:
            return "on"
    if re.match(r'\s*==\s*(?:Ok|Some)\(', suffix[offset:]):
        return "off"
    if re.match(r'\s*!=\s*(?:Ok|Some)\(', suffix[offset:]):
        return "on"
    prefix = source[source.rfind("\n", 0, start) + 1:start]
    return "conditional" if re.search(r'\bmatch\b', prefix) else default


def cache_key_reads(files):
    path = "crates/victory-gpu/src/shader_cache.rs"
    source = rust_without_comments(files[path])
    keys = re.search(r"const KEYED: .*?= \[(.*?)\];", source, re.S)
    for match in re.finditer(QUOTED_KEY, keys[1]):
        yield match[1], (path, source_line(source, keys.start(1) + match.start()), "cache", "unset")
    path = "crates/victory-shader/src/emit/mod.rs"
    reader = files[path].index("for name in SWITCHES.split")
    line = source_line(files[path], reader)
    # Match the string collection performed by the shader crate's build script.
    for name in files:
        if name.startswith("crates/victory-shader/src/") or name == "crates/pandora-shader-abi/src/lib.rs":
            for key in set(re.findall(r'"(VICTORY_[A-Z_0-9]*)"', files[name])):
                yield key, (path, line, "cache", "unset")


def python_reads(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and node.args:
            if ast.unparse(node.func) in {"os.getenv", "os.environ.get"}:
                key = node.args[0]
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    yield key.value, node.lineno
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if ast.unparse(node.value) == "os.environ" and isinstance(node.slice, ast.Constant):
                yield node.slice.value, node.lineno


def inventory(files):
    found = defaultdict(list)
    for path, source in files.items():
        suffix = Path(path).suffix
        if suffix == ".rs":
            for key, site in discover_rust(path, source):
                found[key].append(site)
        elif suffix == ".py":
            for key, line in python_reads(source):
                found[key].append((path, line, "script", "unset"))
        else:
            expr = PS_READ if suffix == ".ps1" else CMD_READ
            locals_ = {key.upper() for key in re.findall(r'^\s*set\s+"?(\w+)=', source, re.I | re.M)}
            locals_.update({"ERRORLEVEL", "CD"})
            for line, text in enumerate(source.splitlines(), 1):
                if text.lstrip().lower().startswith(("#", "rem ", "::")):
                    continue
                for match in expr.finditer(text):
                    key = next(group for group in match.groups() if group).upper()
                    if suffix == ".cmd" and key in locals_:
                        continue
                    if suffix == ".ps1" and re.match(r"\s*=(?!=)", text[match.end():]):
                        continue
                    role = "test" if "/tests/" in path else "script"
                    found[key].append((path, line, role, "unset"))
    for key, site in cache_key_reads(files):
        if site not in found[key]:
            found[key].append(site)
    return found


def launch_settings(files):
    source = rust_without_comments(files[PLAY])
    groups = {match[1]: match[2] for match in ENV_CONST.finditer(source)}
    settings = dict(re.findall(rf'\({QUOTED_KEY},\s*"([^"]*)"\)', groups["SETTINGS"]))
    if not settings:
        raise ValueError("could not read play.rs SETTINGS")
    kept = set(re.findall(QUOTED_KEY, groups["KEPT"]))
    cutoff = re.search(r"#\[cfg\(test\)\]", source)
    derived = set(ENV_SET.findall(source[:cutoff.start()]))
    missing = derived - PLAY_DERIVED.keys()
    if missing:
        raise ValueError("document new play assignments in PLAY_DERIVED: " + ", ".join(sorted(missing)))
    return settings, kept


def menu_settings(source):
    source = rust_without_comments(source)
    constants = dict(CONST.findall(source))
    return {
        constants[key] if key in constants else key.strip('"'): (label, live == "true")
        for key, label, live in MENU_ITEM.findall(source)
    }


def source_links(sites):
    unique = list(dict.fromkeys((path, line) for path, line, _, _ in sites))
    shown = []
    seen_paths = set()
    for path, line in unique:
        if path not in seen_paths:
            shown.append(f"[`{Path(path).name}`](../{path}#L{line})")
            seen_paths.add(path)
        if len(shown) == 3:
            break
    return " · ".join(shown)


def role_for(key, roles, settings, menu, kept):
    if key in UNSAFE_DEFAULTS:
        return "Dev · keep off"
    if key in menu:
        label, live = menu[key]
        return f"F1 · {label}" + (" (live)" if live else "")
    if key in USER_PATHS:
        return "User configuration"
    if key in settings or key in PLAY_DERIVED:
        return "Play"
    if key in kept or key in EARLY_PLAY:
        return "Launcher input"
    if key in DIAGNOSTICS:
        return "Dev · diagnostics"
    if roles <= {"build"}:
        return "Build"
    if roles <= {"test", "cache"} and "test" in roles:
        return "Test" if "cache" not in roles else "Test · cache key"
    if roles <= {"cache"}:
        return "Dev · cache key"
    if roles <= {"script", "test", "example"}:
        return "Tool input"
    if not key.startswith(("VICTORY_", "PANDORA_")):
        return "Host"
    return "Dev"


def render(files, found):
    settings, kept = launch_settings(files)
    menu = menu_settings(files[MENU])
    text = [
        "# Pandora environment reference",
        "",
        "Regenerate this file with `python scripts/generate_environment.py`. Use `--check` to check for drift.",
        "",
        "The **Fresh play** column shows what the built-in launcher supplies before title startup, on Series X",
        "with default CLI options and no saved settings. It also names values the launcher can supply",
        "conditionally. **Unset** means play supplies no value for that input. **Inherited** means the",
        "parent environment can supply it. The **Reader when unset** column describes the value or result",
        "at the reading site. A conditional default follows the linked code, for example when it depends",
        "on another option, a device capability or a path lookup.",
        "",
        "Play checks its startup actions, reads saved F1 choices and assembles the title environment.",
        "It clears inherited `VICTORY_*` entries except the keep-list, then applies its settings.",
        "Use F1 for user settings. For scoped development runs, `play --set NAME=value` overrides launcher",
        "settings. F1 menu state and restart transport have their own inputs. [Launcher](../apps/pandora/src/play.rs)",
        "",
        "**Keep `VICTORY_INPLACE` and `VICTORY_INPLACE_PROBE` off.**",
        "Opening D3D12 heaps over existing addresses or file mappings has caused driver crashes.",
        "",
        "F1 rows show the corresponding menu label. **Play** marks settings supplied by the built-in",
        "launcher. **Dev** covers renderer experiments, diagnostics and internal switches, including",
        "opt-in instrumentation that does no work while disabled. Host, Cargo and test inputs are also",
        "listed. An **on** or **off** reader result refers to that check. Some settings have multiple",
        "readers. The source links are representative. [Menu](../crates/victory-gpu/src/host/menu.rs) ·",
        "[Switch conventions](../crates/victory-gpu/src/switch.rs)",
        "",
        "| Variable | Use | Fresh play | Reader when unset | Read or assignment site |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key in sorted(found.keys() | settings.keys() | kept | PLAY_DERIVED.keys() | menu.keys()):
        raw_sites = found[key]
        roles = {site[2] for site in raw_sites} or {"launcher"}
        sites = raw_sites
        sites = [s for s in sites if s[2] == "runtime"] or [s for s in sites if s[2] != "cache"] or sites
        role = role_for(key, roles, settings, menu, kept)
        context = []
        for path, group in [(PLAY, settings.keys() | PLAY_DERIVED.keys() | kept), (MENU, menu)]:
            if key in group:
                match = re.search(rf'"{key}"', files[path])
                context.append((path, source_line(files[path], match.start()), "launcher", "unset"))
        if key in settings:
            fresh = f"`{settings[key]}`"
        elif key in PLAY_DERIVED:
            fresh = PLAY_DERIVED[key]
        elif roles <= {"build"}:
            fresh = "build-time"
        elif key in kept or key in EARLY_PLAY or not key.startswith("VICTORY_"):
            fresh = "inherited"
        else:
            fresh = "unset"
        defaults = list(dict.fromkeys(s[3] for s in sites if s[3]))
        if len(defaults) > 1 and "unset" in defaults:
            defaults.remove("unset")
        default = RUNTIME_DEFAULTS.get(key) or " / ".join(defaults) or "unset"
        text.append(f"| `{key}` | {role} | {fresh} | {default} | {source_links(sites + context)} |")
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed document for drift.")
    args = parser.parse_args()
    files = sources()
    found = inventory(files)
    generated = render(files, found).encode("utf-8")
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != generated:
            parser.exit(1, "docs/environment.md is stale. Run python scripts/generate_environment.py.\n")
    else:
        OUTPUT.write_bytes(generated)
    print(f"docs/environment.md: {len(found)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
