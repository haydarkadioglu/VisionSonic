"""
NASA Image and Video Library API client.
https://images-api.nasa.gov
No API key required for searches.
"""
import requests
from dataclasses import dataclass
from typing import List, Optional
import io


_BASE = "https://images-api.nasa.gov"
_TIMEOUT = 10   # seconds


@dataclass
class NasaImage:
    nasa_id:    str
    title:      str
    date:       str
    description: str
    thumb_url:  str
    asset_url:  str   # link that resolves to the actual file list


class NasaClient:
    """Thin synchronous wrapper around the NASA image library API."""

    def search(
        self,
        query: str,
        limit: int = 12,
        year_start: Optional[int] = None,
    ) -> List[NasaImage]:
        """
        Search for images.  Returns up to *limit* results.
        The query is sent as-is – do not append keywords here;
        let the caller be specific.
        """
        params: dict = {"q": query, "media_type": "image"}
        if year_start:
            params["year_start"] = year_start

        try:
            r = requests.get(f"{_BASE}/search", params=params, timeout=_TIMEOUT)
            r.raise_for_status()
        except Exception as exc:
            print(f"[NASA API] search failed: {exc}")
            return []

        items = r.json().get("collection", {}).get("items", [])[:limit]
        results: List[NasaImage] = []
        for item in items:
            data  = item.get("data", [{}])[0]
            links = item.get("links", [{}])
            thumb = next(
                (lnk["href"] for lnk in links if lnk.get("rel") == "preview"),
                links[0].get("href", "") if links else "",
            )
            results.append(NasaImage(
                nasa_id     = data.get("nasa_id", ""),
                title       = data.get("title", "Untitled"),
                date        = data.get("date_created", "")[:10],
                description = data.get("description", "")[:200],
                thumb_url   = thumb,
                asset_url   = item.get("href", ""),
            ))
        return results

    def get_image_bytes(self, image: NasaImage) -> Optional[bytes]:
        """
        Fetch the highest-resolution JPEG/PNG available for *image*.
        Returns raw bytes or None on failure.
        """
        # Step 1 – resolve the asset URL to get the file list
        try:
            r = requests.get(image.asset_url, timeout=_TIMEOUT)
            r.raise_for_status()
            files: List[str] = r.json()
        except Exception as exc:
            print(f"[NASA API] asset list failed: {exc}")
            return None

        # Step 2 – pick best resolution: ~orig > ~large > first image file
        def _priority(url: str) -> int:
            if "~orig" in url:   return 0
            if "~large" in url:  return 1
            if url.lower().endswith((".jpg", ".jpeg", ".png")): return 2
            return 99

        image_files = [f for f in files if not f.endswith((".json", ".vtt", ".srt"))]
        if not image_files:
            return None
        best = min(image_files, key=_priority)

        # Step 3 – download
        try:
            r = requests.get(best, timeout=30, stream=True)
            r.raise_for_status()
            buf = io.BytesIO()
            for chunk in r.iter_content(65536):
                buf.write(chunk)
            return buf.getvalue()
        except Exception as exc:
            print(f"[NASA API] download failed: {exc}")
            return None

    def fetch_thumb_bytes(self, url: str) -> Optional[bytes]:
        """Download thumbnail bytes."""
        try:
            r = requests.get(url, timeout=_TIMEOUT)
            r.raise_for_status()
            return r.content
        except Exception:
            return None
