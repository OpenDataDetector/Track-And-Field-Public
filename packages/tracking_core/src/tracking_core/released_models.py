"""Released checkpoints and run plans: list, fetch, verify and resolve the files in `models/manifest.json`.

Stdlib only. Files are identified by size and SHA-256. Resolution looks, in order, in the cache
(`$MODEL_CACHE`, default `<repo>/.models`) and in the directories of `$MODEL_SEARCH_PATH` (colon-separated,
searched recursively by filename). `fetch` downloads `MODEL_BASE_URL + filename` when `MODEL_BASE_URL` is set,
otherwise the record's `url`: a file of the Zenodo record named by the manifest's `doi`, which answers once that
record is published. A record with `member` is a file inside a tar archive: `url` is the archive, which is
downloaded once into the cache, and the member is extracted. An archive already in the cache or in a directory of
`$MODEL_SEARCH_PATH` (for example a download of the whole record) is used without the network, by `verify` too.
In every case the bytes are kept only if their size and SHA-256 equal the record's.

    python scripts/models.py list [--kind checkpoint] [--used-by highpt]
    python scripts/models.py fetch checkpoint.maskformer.pl_eg_pu200_ext84k --dependencies
    python scripts/models.py verify --all
    python scripts/models.py path checkpoint.acorn.9n4w1opj.step2424000
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DEFAULT_MANIFEST = REPO / "models" / "manifest.json"
PLACEHOLDER_HOST = "example.invalid"


def sha256_of(path):
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path, record):
    """True if `path` is a file with the size and SHA-256 of a manifest record."""
    path = Path(path)
    return path.is_file() and path.stat().st_size == record["size_bytes"] and sha256_of(path) == record["sha256"]


class Manifest:
    """Read-only view of models/manifest.json with dependency closure and verified resolution.

    Args:
        path: the manifest file.
        cache: download directory (default `$MODEL_CACHE`, else `<repo>/.models`).
        search: directories searched for local copies, as a list or a colon-separated string (default
            `$MODEL_SEARCH_PATH`).
    """

    def __init__(self, path=DEFAULT_MANIFEST, cache=None, search=None):
        self.path = Path(path)
        data = json.loads(self.path.read_text())
        if data.get("schema_version") != 1 or not isinstance(data.get("artifacts"), dict):
            raise ValueError("Expected a model manifest with schema_version 1")
        self.artifacts = data["artifacts"]
        self.doi = data.get("doi")
        self.archives = data.get("archives") or {}
        for name, record in self.artifacts.items():
            if len(record.get("sha256", "")) != 64 or not isinstance(record.get("size_bytes"), int):
                raise ValueError(f"{name}: missing sha256 or size_bytes")
            if not record.get("filename") or Path(record["filename"]).name != record["filename"]:
                raise ValueError(f"{name}: filename must be a bare file name")
            if "member" in record and (not record["member"] or Path(record["member"]).name != record["member"]):
                raise ValueError(f"{name}: member must be a bare file name inside the archive")
            for dependency in record.get("depends_on", []):
                if dependency not in self.artifacts:
                    raise ValueError(f"{name}: unknown dependency {dependency}")
        self.cache = Path(cache or os.environ.get("MODEL_CACHE") or REPO / ".models")
        search = search if search is not None else os.environ.get("MODEL_SEARCH_PATH", "")
        self.search = [Path(p) for p in search.split(os.pathsep) if p] if isinstance(search, str) else list(search)

    def closure(self, names):
        """`names` and everything they depend on (`depends_on`, recursively), dependencies first."""
        ordered, done, active = [], set(), set()

        def visit(name):
            if name not in self.artifacts:
                raise KeyError(f"Unknown artifact: {name}")
            if name in active:
                raise ValueError(f"Dependency cycle at {name}")
            if name in done:
                return
            active.add(name)
            for dependency in self.artifacts[name].get("depends_on", []):
                visit(dependency)
            active.discard(name)
            done.add(name)
            ordered.append(name)

        for name in names:
            visit(name)
        return ordered

    def cache_path(self, name):
        """Where `name` is stored in the cache (it may not exist yet)."""
        return self.cache / self.artifacts[name]["filename"]

    def candidates(self, name):
        """Unverified local paths that may hold `name`: the cache, then each search directory."""
        filename = self.artifacts[name]["filename"]
        yield self.cache_path(name)
        for root in self.search:
            direct = root / filename
            if direct.is_file():
                yield direct
            elif root.is_dir():
                yield from root.rglob(filename)

    def resolve(self, name, download=False):
        """Verified local path of `name`; with `download`, fetch it into the cache when no copy is found. A member of
        an archive that is already local (cache or `$MODEL_SEARCH_PATH`) is extracted into the cache without
        `download`: no network is needed for it."""
        record = self.artifacts[name]
        for path in self.candidates(name):
            if matches(path, record):
                return path
        if record.get("member") and self.local_archive(name) is not None:
            return self.download(name)
        if not download:
            raise FileNotFoundError(
                f"No verified copy of {name} ({record['filename']}); run "
                f"`python scripts/models.py fetch {name}` or set MODEL_SEARCH_PATH."
            )
        return self.download(name)

    def archive_of(self, name):
        """File name of the tar archive that holds `name` in the release; None for a file released on its own."""
        record = self.artifacts[name]
        if not record.get("member"):
            return None
        return Path(urllib.parse.unquote(urllib.parse.urlparse(record["url"]).path)).name

    def url(self, name):
        """Where `name` is downloaded from: its own file, or the archive that holds it (record key `member`)."""
        record = self.artifacts[name]
        base = os.environ.get("MODEL_BASE_URL")
        url = base.rstrip("/") + "/" + (self.archive_of(name) or record["filename"]) if base else record["url"]
        if PLACEHOLDER_HOST in url:
            raise ValueError(
                f"{name}: the manifest URL is a placeholder ({url}); set MODEL_BASE_URL to the release host."
            )
        return url

    def partial(self, target):
        """A new temporary file next to `target`, renamed onto it once its bytes are verified."""
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=target.parent, suffix=".partial")
        os.close(fd)
        return Path(temporary)

    def retrieve(self, name, url, target):
        """Download `url` into `target` (no verification here); `name` is used in the error message."""
        try:
            with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
        except urllib.error.HTTPError as error:
            hint = f" The files are in the record doi:{self.doi} once it is published." if self.doi else ""
            raise OSError(
                f"{name}: HTTP {error.code} from {url}.{hint} MODEL_BASE_URL selects another host."
            ) from error

    def local_archive(self, name):
        """A local copy of the archive that holds `name`, in the cache or in a directory of `$MODEL_SEARCH_PATH`
        (a download of the record); None if there is none. An archive listed under the manifest's `archives` is used
        only if its size and SHA-256 equal that entry."""
        archive = self.archive_of(name)
        known = self.archives.get(archive)
        for root in (self.cache, *self.search):
            direct = root / archive
            paths = [direct] if direct.is_file() or root == self.cache or not root.is_dir() else root.rglob(archive)
            for path in paths:
                if path.is_file() and (known is None or matches(path, known)):
                    return path
        return None

    def archive(self, name):
        """Local copy of the archive that holds `name`: the one in the cache or in `$MODEL_SEARCH_PATH`, or a new
        download into the cache. An archive listed under the manifest's `archives` is kept only if its size and
        SHA-256 equal that entry."""
        local = self.local_archive(name)
        if local is not None:
            return local
        archive = self.archive_of(name)
        known = self.archives.get(archive)
        path = self.cache / archive
        temporary = self.partial(path)
        try:
            self.retrieve(name, self.url(name), temporary)
            if known is not None and not matches(temporary, known):
                raise ValueError(f"{name}: the downloaded {archive} differs from the manifest size/SHA-256")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def download(self, name):
        """Fetch `name` into the cache. The bytes are kept only if their size and SHA-256 equal the record's,
        whether they come from a file of their own or from a member of a tar archive."""
        record = self.artifacts[name]
        target = self.cache_path(name)
        temporary = self.partial(target)
        try:
            if record.get("member"):
                archive = self.archive(name)
                with tarfile.open(archive) as tar:
                    try:
                        member = tar.extractfile(record["member"])
                    except KeyError:
                        member = None
                    if member is None:
                        raise ValueError(f"{name}: {archive} has no file named {record['member']}")
                    with member, temporary.open("wb") as stream:
                        shutil.copyfileobj(member, stream, 1 << 20)
                source = f"{record['member']} of {archive} (delete that file to download it again)"
            else:
                self.retrieve(name, self.url(name), temporary)
                source = "downloaded bytes"
            if not matches(temporary, record):
                raise ValueError(f"{name}: {source} differ from the manifest size/SHA-256")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


def select(manifest, args):
    """Artifact IDs chosen by the command line: the named IDs or --all, filtered by --kind and --used-by, and with
    --dependencies their dependency closure."""
    names = list(manifest.artifacts) if getattr(args, "all", False) else list(getattr(args, "ids", []) or [])
    if getattr(args, "kind", None):
        names = [n for n in names or manifest.artifacts if manifest.artifacts[n]["kind"] == args.kind]
    if getattr(args, "used_by", None):
        names = [n for n in names or manifest.artifacts if args.used_by in manifest.artifacts[n].get("used_by", [])]
    if getattr(args, "dependencies", False):
        names = manifest.closure(names)
    if not names:
        raise SystemExit("Name artifact IDs, or use --all, --kind or --used-by.")
    return names


def main(argv=None):
    """`scripts/models.py`: list, fetch, verify or print the path of released files; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache", type=Path, help="Download/cache directory (default $MODEL_CACHE or <repo>/.models).")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("list", "fetch", "verify", "path"):
        sub = actions.add_parser(action)
        sub.add_argument("ids", nargs="*")
        sub.add_argument("--all", action="store_true")
        sub.add_argument("--kind")
        sub.add_argument("--used-by", help="Paper result collection, e.g. pattern-recognition, filter-swap, highpt.")
        sub.add_argument("--dependencies", action="store_true")
    args = parser.parse_args(argv)
    manifest = Manifest(args.manifest, cache=args.cache)
    if args.action == "list":
        names = (
            select(manifest, args) if (args.ids or args.all or args.kind or args.used_by) else list(manifest.artifacts)
        )
        total = 0
        for name in names:
            record = manifest.artifacts[name]
            total += record["size_bytes"]
            print(f"{record['size_bytes'] / 1e6:10.1f} MB  {record['kind']:<18} {name}  {record['sha256'][:12]}")
        print(f"{len(names)} artifacts, {total / 1e9:.2f} GB")
        return 0
    failures = 0
    for name in select(manifest, args):
        try:
            path = manifest.resolve(name, download=args.action == "fetch")
            print(f"{name}\t{path}" if args.action != "verify" else f"ok\t{name}\t{path}")
        except (OSError, ValueError) as error:
            failures += 1
            print(f"FAILED\t{name}\t{error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
