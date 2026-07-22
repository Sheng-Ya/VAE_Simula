"""Download every MVD VTK mesh from the shared Google Drive into datasets/VTK_MVD.

Drive layout (folder ``SSCP_26``, id ``1_a9SKzUW5f81GAQm2uynchiGQqsuCZZb``)::

    SSCP_26/
        11/  vtk-meshes/  11_EPICARDIAL_000.vtk, 11_EPICARDIAL_001.vtk, ...
        15/  vtk-meshes/  15_...
        114/ ...

Google Drive's "download folder" zips the whole tree and fails here (too many
files / the >50-files-per-folder limit on the anonymous endpoint), but every file
is individually accessible. This script lists the tree via the Drive REST API and
downloads each ``*.vtk`` into ``datasets/VTK_MVD/<patient>/`` (the ``vtk-meshes``
level is flattened away). It is **resumable** — a file already present with the
right size is skipped — so you can re-run it after an interruption.

--------------------------------------------------------------------------------
AUTH — pick whichever matches how the Drive is shared:

(A) Folder shared "Anyone with the link"  ->  API KEY (simplest, no OAuth):
      1. https://console.cloud.google.com/  -> create/select a project
      2. APIs & Services -> Library -> enable "Google Drive API"
      3. APIs & Services -> Credentials -> Create credentials -> API key
      4. run:  python datasets/download_mvd_vtk.py --api-key YOUR_KEY
         (or set the env var GDRIVE_API_KEY and omit the flag)
    If you get 403/404 the folder is NOT public — ask Giulia to set the SSCP_26
    share to "Anyone with the link (Viewer)", or use (B).

(B) Folder shared to your Google account  ->  OAuth (works for private data):
      1. In the same GCP project: Credentials -> Create credentials ->
         OAuth client ID -> "Desktop app". Download the JSON.
      2. Save it as  datasets/credentials.json
      3. pip/uv install the two OAuth libs (one-off):
             uv pip install google-auth-oauthlib google-api-python-client
      4. run:  python datasets/download_mvd_vtk.py --oauth
         A browser window opens once to authorise; the token is cached in
         datasets/token.json for next time.

Only ``requests`` is needed for (A); (B) additionally needs google-auth-oauthlib.

Usage examples::

    python datasets/download_mvd_vtk.py --api-key AIza...        # public folder
    GDRIVE_API_KEY=AIza... python datasets/download_mvd_vtk.py
    python datasets/download_mvd_vtk.py --oauth                  # private folder
    python datasets/download_mvd_vtk.py --api-key AIza... --patients 11 15 114
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests

API = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_ROOT_ID = "1_a9SKzUW5f81GAQm2uynchiGQqsuCZZb"  # SSCP_26
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "datasets" / "VTK_MVD"
HERE = Path(__file__).resolve().parent


def parse_folder_id(value: str) -> str:
    """Accept a raw folder id or a ``.../folders/<id>...`` share URL."""
    if "/folders/" in value:
        value = value.split("/folders/", 1)[1]
    return value.split("?", 1)[0].split("/", 1)[0]


def _oauth_token() -> str:
    """Interactive OAuth (cached in datasets/token.json); returns an access token."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        sys.exit(
            "OAuth mode needs extra libs:\n"
            "    uv pip install google-auth-oauthlib google-api-python-client"
        )

    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    token_path = HERE / "token.json"
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            cred_path = HERE / "credentials.json"
            if not cred_path.exists():
                sys.exit(
                    f"OAuth mode needs an OAuth client file at {cred_path}.\n"
                    "See this script's docstring, section (B)."
                )
            creds = InstalledAppFlow.from_client_secrets_file(
                str(cred_path), scopes
            ).run_local_server(port=0)
        token_path.write_text(creds.to_json())
    return creds.token


class Drive:
    """Minimal Drive v3 REST client (list + media download) over ``requests``."""

    def __init__(self, api_key: str | None = None, use_oauth: bool = False) -> None:
        self.session = requests.Session()
        # supportsAllDrives/includeItemsFromAllDrives make this work for both My
        # Drive folders and Shared Drives.
        self.params = {
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        self.headers: dict[str, str] = {}
        if use_oauth:
            self.headers["Authorization"] = f"Bearer {_oauth_token()}"
        elif api_key:
            self.params["key"] = api_key
        else:  # pragma: no cover - guarded in main()
            raise ValueError("Provide either api_key or use_oauth=True.")

    def _get(self, url: str, params: dict, stream: bool = False) -> requests.Response:
        merged = {**self.params, **params}
        for attempt in range(5):
            r = self.session.get(
                url, params=merged, headers=self.headers, stream=stream, timeout=180
            )
            if r.status_code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(2**attempt)
                continue
            if r.status_code in (401, 403, 404):
                raise SystemExit(
                    f"Drive API returned {r.status_code} for {url}.\n"
                    f"  {r.text[:300]}\n"
                    "-> With an API key this usually means the folder is not shared "
                    "'Anyone with the link'. Ask for public link-sharing, or use "
                    "--oauth (see docstring section B)."
                )
            r.raise_for_status()
            return r
        raise SystemExit(f"Giving up on {url} after repeated transient errors.")

    def get_metadata(self, file_id: str) -> dict:
        """Resolve a file/folder's metadata (raises a clear error if unreadable).

        Used as a preflight: with an API key an account-shared (non-public) folder
        returns 404 here, so we fail fast with a helpful message instead of an
        empty ``files.list`` that silently looks like an empty folder.
        """
        return self._get(f"{API}/{file_id}", {"fields": "id, name, mimeType"}).json()

    def list_children(self, folder_id: str) -> list[dict]:
        """All non-trashed children of ``folder_id`` (paginated, no 50 limit)."""
        out: list[dict] = []
        page_token: str | None = None
        while True:
            params = {
                "q": f"'{folder_id}' in parents and trashed=false",
                "fields": "nextPageToken, files(id, name, mimeType, size)",
                "pageSize": 1000,
                "orderBy": "name",
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._get(API, params).json()
            out.extend(data.get("files", []))
            page_token = data.get("nextPageToken")
            if not page_token:
                return out

    def collect_vtks(self, folder_id: str) -> list[dict]:
        """Recursively gather every ``*.vtk`` file under ``folder_id``."""
        vtks: list[dict] = []
        for item in self.list_children(folder_id):
            if item["mimeType"] == FOLDER_MIME:
                vtks.extend(self.collect_vtks(item["id"]))
            elif item["name"].lower().endswith(".vtk"):
                vtks.append(item)
        return vtks

    def download(self, file_id: str, dest: Path) -> None:
        """Stream a file's bytes to ``dest`` (atomic via a .part temp file)."""
        r = self._get(f"{API}/{file_id}", {"alt": "media"}, stream=True)
        tmp = dest.with_name(dest.name + ".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
        tmp.replace(dest)


def _up_to_date(dest: Path, expected_size: str | None) -> bool:
    """True if ``dest`` already exists with the expected byte size."""
    if not dest.exists():
        return False
    if expected_size is None:
        return True  # size unknown from the API -> assume the existing file is fine
    return dest.stat().st_size == int(expected_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api-key", default=os.environ.get("GDRIVE_API_KEY"),
                    help="Google API key (or set env GDRIVE_API_KEY). For a "
                         "public 'anyone with the link' folder.")
    ap.add_argument("--oauth", action="store_true",
                    help="Use OAuth (datasets/credentials.json) for a folder "
                         "shared to your account instead of an API key.")
    ap.add_argument("--folder", default=DEFAULT_ROOT_ID,
                    help="Root folder id or share URL (default: SSCP_26).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"Output directory (default: {DEFAULT_OUT}).")
    ap.add_argument("--patients", nargs="*", default=None,
                    help="Only these patient folder names (default: all).")
    args = ap.parse_args()

    if not args.oauth and not args.api_key:
        ap.error("give --api-key (public folder) or --oauth (account-shared). "
                 "See the module docstring for how to obtain either.")

    root_id = parse_folder_id(args.folder)
    drive = Drive(api_key=args.api_key, use_oauth=args.oauth)
    args.out.mkdir(parents=True, exist_ok=True)

    # Preflight: confirm we can actually see the root. With an API key an
    # account-shared (non-public) folder fails here with a clear 404 message,
    # rather than an empty listing that looks like an empty folder.
    root_meta = drive.get_metadata(root_id)
    print(f"Root folder: {root_meta.get('name')}  ({root_id})")

    patients = [p for p in drive.list_children(root_id)
                if p["mimeType"] == FOLDER_MIME]
    if args.patients:
        wanted = set(args.patients)
        patients = [p for p in patients if p["name"] in wanted]
    if not patients:
        sys.exit("No patient sub-folders found under the root folder.")

    print(f"Root {root_id}: {len(patients)} patient folder(s) -> {args.out}\n")
    n_down = n_skip = n_fail = 0
    for p in patients:
        pdir = args.out / p["name"]
        pdir.mkdir(parents=True, exist_ok=True)
        vtks = drive.collect_vtks(p["id"])
        print(f"[{p['name']}] {len(vtks)} vtk file(s)")
        for f in vtks:
            dest = pdir / f["name"]
            if _up_to_date(dest, f.get("size")):
                n_skip += 1
                continue
            try:
                drive.download(f["id"], dest)
                n_down += 1
                print(f"    downloaded {f['name']}")
            except Exception as exc:  # noqa: BLE001 - keep going, report at end
                n_fail += 1
                print(f"    FAILED {f['name']}: {exc}")

    print(f"\nDone. downloaded={n_down}  skipped(existing)={n_skip}  failed={n_fail}")
    if n_fail:
        sys.exit(f"{n_fail} file(s) failed — re-run to retry (already-downloaded "
                 "files are skipped).")


if __name__ == "__main__":
    main()
