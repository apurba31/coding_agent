"""Optional local-browser verification restricted to loopback web servers."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse


def validate_local_url(url: str) -> str:
    """Allow only localhost and loopback IP URLs before browser navigation."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Browser checks require an http(s) URL on localhost")
    host = parsed.hostname.casefold()
    is_loopback = host == "localhost"
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if not is_loopback:
        raise ValueError("Browser checks are restricted to localhost and loopback IPs")
    return url


def verify_local_page(url: str, screenshot_path: str) -> dict[str, str]:
    """Open a local page with optional Playwright and capture basic evidence."""
    validate_local_url(url)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError(
            "Install the optional browser extra and Playwright browser first"
        ) from error
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()

            def allow_local_request(route) -> None:
                request_url = route.request.url
                if request_url.startswith(("data:", "blob:")):
                    route.continue_()
                    return
                try:
                    validate_local_url(request_url)
                except ValueError:
                    route.abort()
                else:
                    route.continue_()

            page.route("**/*", allow_local_request)
            page.goto(url, wait_until="networkidle", timeout=15_000)
            page.screenshot(path=screenshot_path, full_page=True)
            return {"title": page.title(), "text": page.locator("body").inner_text()[:10_000]}
        finally:
            browser.close()
