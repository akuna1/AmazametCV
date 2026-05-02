from pathlib import Path
import argparse

from yt_dlp import YoutubeDL


OUTPUT_DIR = Path("downloads")


def build_format_selector(max_height: int | None) -> str:
    """Build a yt-dlp format selector with an optional max video height."""
    if max_height is None:
        return "mp4/bestvideo+bestaudio/best"

    return (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]/best"
    )


def download_video(
    url: str,
    output_dir: Path = OUTPUT_DIR,
    max_height: int | None = None,
    cookies_from_browser: str | None = None,
) -> Path:
    """
    Download a video from a URL and return the downloaded file path.

    Note:
    Make sure you have the right to download and use the target video.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    node_path = "/Users/erdem/.nvm/versions/node/v22.15.0/bin/node"
    ydl_options = {
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "format": build_format_selector(max_height),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "js_runtimes": [f"node:{node_path}"],
        "allow_remote_components": ["ejs:github"],
    }
    if cookies_from_browser:
        ydl_options["cookiesfrombrowser"] = (cookies_from_browser,)

    with YoutubeDL(ydl_options) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = Path(ydl.prepare_filename(info))

        # If the final merged file is mp4, prefer that path.
        if downloaded_path.suffix.lower() != ".mp4":
            merged_path = downloaded_path.with_suffix(".mp4")
            if merged_path.exists():
                downloaded_path = merged_path

    return downloaded_path


def main() -> None:
    """Read a URL from the command line and download the video."""
    parser = argparse.ArgumentParser(
        description="Download a video from a URL for content you are allowed to download."
    )
    parser.add_argument("url", help="Video URL")
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Maximum video height, for example 720",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER",
        help="Extract cookies from browser (chrome, firefox, safari, edge)",
    )
    args = parser.parse_args()

    url = args.url
    downloaded_path = download_video(url, max_height=args.height, cookies_from_browser=args.cookies_from_browser)
    print(f"Downloaded video: {downloaded_path}")


if __name__ == "__main__":
    main()
